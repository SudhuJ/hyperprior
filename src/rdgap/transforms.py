"""Analysis/synthesis transforms that expose their output as a list of subbands.

Both transforms present coefficients the same way, as a list of 2-D subband
arrays, so one entropy coder and one bit-allocation analysis serve both:

* BlockDCT: the n x n block DCT, regrouped so band (u, v) holds coefficient
  (u, v) of every block (an (H/n) x (W/n) image per frequency).
* CDF97: the multi-level CDF 9/7 wavelet (JPEG 2000's irreversible
  transform), implemented with lifting and whole-sample symmetric extension.

Every band is scaled by its synthesis gain (the L2 norm of the image produced
by a unit coefficient in that band). After this normalisation a quantisation
error e in any band costs about e^2 of pixel-domain squared error, so a single
step size is MSE-balanced across bands. That is the setting in which reverse
water-filling over bands is meaningful (step 2 of the roadmap).
"""

from functools import lru_cache

import numpy as np


class Transform:
    block: int  # image sides must be a multiple of this

    def band_shapes(self, h: int, w: int) -> list[tuple[int, int]]:
        raise NotImplementedError

    def forward(self, x: np.ndarray) -> list[np.ndarray]:
        raise NotImplementedError

    def inverse(self, bands: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError


# --------------------------------------------------------------------------- DCT


def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix C, so that coef = C @ block @ C.T."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    c[0] /= np.sqrt(2.0)
    return c


def zigzag(n: int) -> list[tuple[int, int]]:
    return sorted(
        ((u, v) for u in range(n) for v in range(n)),
        key=lambda p: (p[0] + p[1], p[0] if (p[0] + p[1]) % 2 else p[1]),
    )


class BlockDCT(Transform):
    """n x n block DCT. Orthonormal, so every band gain is exactly 1."""

    def __init__(self, n: int = 8):
        self.n = self.block = n
        self.c = dct_matrix(n)
        self.order = zigzag(n)

    def band_shapes(self, h, w):
        return [(h // self.n, w // self.n)] * (self.n * self.n)

    def forward(self, x):
        n = self.n
        h, w = x.shape
        blocks = x.reshape(h // n, n, w // n, n).transpose(0, 2, 1, 3)
        coef = self.c @ blocks @ self.c.T
        return [coef[:, :, u, v].copy() for u, v in self.order]

    def inverse(self, bands):
        n = self.n
        bh, bw = bands[0].shape
        coef = np.empty((bh, bw, n, n))
        for (u, v), b in zip(self.order, bands):
            coef[:, :, u, v] = b
        blocks = self.c.T @ coef @ self.c
        return blocks.transpose(0, 2, 1, 3).reshape(bh * n, bw * n)


# ---------------------------------------------------------------------- CDF 9/7

_A, _B, _G, _D = -1.586134342059924, -0.052980118572961, 0.882911075530934, 0.443506852043971
_K = 1.230174104914001


def _right(s):  # s[i+1], mirrored at the end (x[N] = x[N-2])
    return np.concatenate([s[..., 1:], s[..., -1:]], axis=-1)


def _left(d):  # d[i-1], mirrored at the start (x[-1] = x[1])
    return np.concatenate([d[..., :1], d[..., :-1]], axis=-1)


def _fwd1d(x):
    """One lifting level along the last axis (even length) -> (low, high)."""
    s = x[..., 0::2].copy()
    d = x[..., 1::2].copy()
    d += _A * (s + _right(s))
    s += _B * (_left(d) + d)
    d += _G * (s + _right(s))
    s += _D * (_left(d) + d)
    return s / _K, d * _K


def _inv1d(s, d):
    s = s * _K
    d = d / _K
    s -= _D * (_left(d) + d)
    d -= _G * (s + _right(s))
    s -= _B * (_left(d) + d)
    d -= _A * (s + _right(s))
    x = np.empty(s.shape[:-1] + (2 * s.shape[-1],))
    x[..., 0::2] = s
    x[..., 1::2] = d
    return x


def _fwd2d(a):
    lo, hi = _fwd1d(a)  # horizontal filtering
    ll, lh = (t.T for t in _fwd1d(lo.T))  # vertical filtering
    hl, hh = (t.T for t in _fwd1d(hi.T))
    return ll, hl, lh, hh


def _inv2d(ll, hl, lh, hh):
    lo = _inv1d(ll.T, lh.T).T
    hi = _inv1d(hl.T, hh.T).T
    return _inv1d(lo, hi)


def _raw_forward(x, levels):
    details = []
    a = x
    for _ in range(levels):
        a, hl, lh, hh = _fwd2d(a)
        details.append((hl, lh, hh))
    bands = [a]
    for trio in reversed(details):  # coarsest detail level first
        bands.extend(trio)
    return bands


def _raw_inverse(bands, levels):
    a = bands[0]
    for i in range(levels):
        a = _inv2d(a, *bands[1 + 3 * i : 4 + 3 * i])
    return a


@lru_cache(maxsize=None)
def _cdf97_gains(levels: int) -> tuple[float, ...]:
    """Synthesis L2 norm per band, measured with an impulse at a band's centre."""
    side = (2**levels) * 16
    shapes = CDF97(levels, normalise=False).band_shapes(side, side)
    gains = []
    for k, (h, w) in enumerate(shapes):
        bands = [np.zeros(s) for s in shapes]
        bands[k][h // 2, w // 2] = 1.0
        gains.append(float(np.linalg.norm(_raw_inverse(bands, levels))))
    return tuple(gains)


class CDF97(Transform):
    def __init__(self, levels: int = 5, normalise: bool = True):
        self.levels = levels
        self.block = 2**levels
        self.gains = _cdf97_gains(levels) if normalise else (1.0,) * (3 * levels + 1)

    def band_shapes(self, h, w):
        L = self.levels
        shapes = [(h >> L, w >> L)]
        for lev in range(L, 0, -1):
            shapes += [(h >> lev, w >> lev)] * 3
        return shapes

    def forward(self, x):
        return [b * g for b, g in zip(_raw_forward(x, self.levels), self.gains)]

    def inverse(self, bands):
        return _raw_inverse([b / g for b, g in zip(bands, self.gains)], self.levels)


def make_transform(name: str, param: int) -> Transform:
    if name == "dct":
        return BlockDCT(param)
    if name == "cdf97":
        return CDF97(param)
    raise ValueError(f"unknown transform {name!r}")
