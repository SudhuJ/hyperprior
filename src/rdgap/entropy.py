"""Adaptive binary range coder and a context-modelled coefficient coder.

The range coder follows the LZMA design: 32-bit range, carry propagation via a
cached byte, 11-bit probabilities updated with a shift of 5. Each quantised
coefficient q is binarised as

    significance (q != 0)                     adaptive, context = band x neighbours
    sign                                      bypass (1 bit)
    |q| > 1, |q| > 2, ..., |q| > NGT          adaptive, context = band x neighbours x k
    escape: Exp-Golomb of |q| - NGT           adaptive prefix, bypass suffix

The neighbour context is |left| + |top| inside the same band (0, 1-2, >2).
This is a backward-adaptive model with no side information: it is the classical
counterpart of the learned context model (Minnen et al., 2018), which matters
for step 3 of the roadmap.

Everything is integer arithmetic, so the decoder reproduces the encoder's
probability states exactly.
"""

import numpy as np
from numba import njit

TOP = 1 << 24
PROB_ONE = 1 << 11
PROB_INIT = PROB_ONE // 2
MOVE = 5
NGT = 14  # number of adaptive "greater than k" flags before the Exp-Golomb escape
NEG = 24  # Exp-Golomb prefix contexts per band class
NNB = 3  # neighbour-context classes

# ------------------------------------------------------------------ range coder
# Encoder state st: [low, range, cache, cache_size, out_pos]
# Decoder state dt: [range, code, in_pos]


@njit(cache=True)
def _shift_low(st, out):
    low = st[0]
    if low < 0xFF000000 or low >= (1 << 32):
        carry = low >> 32
        temp = st[2]
        while True:
            out[st[4]] = (temp + carry) & 0xFF
            st[4] += 1
            temp = 0xFF
            st[3] -= 1
            if st[3] == 0:
                break
        st[2] = (low >> 24) & 0xFF
    st[3] += 1
    st[0] = (low & 0x00FFFFFF) << 8


@njit(cache=True)
def _enc_bit(st, out, probs, i, bit):
    p = probs[i]
    bound = (st[1] >> 11) * p
    if bit == 0:
        st[1] = bound
        probs[i] = p + ((PROB_ONE - p) >> MOVE)
    else:
        st[0] += bound
        st[1] -= bound
        probs[i] = p - (p >> MOVE)
    while st[1] < TOP:
        st[1] <<= 8
        _shift_low(st, out)


@njit(cache=True)
def _enc_direct(st, out, bit):
    st[1] >>= 1
    if bit:
        st[0] += st[1]
    while st[1] < TOP:
        st[1] <<= 8
        _shift_low(st, out)


@njit(cache=True)
def _next_byte(dt, inp):
    pos = dt[2]
    dt[2] += 1
    return inp[pos] if pos < inp.size else 0


@njit(cache=True)
def _dec_bit(dt, inp, probs, i):
    p = probs[i]
    bound = (dt[0] >> 11) * p
    if dt[1] < bound:
        dt[0] = bound
        probs[i] = p + ((PROB_ONE - p) >> MOVE)
        bit = 0
    else:
        dt[1] -= bound
        dt[0] -= bound
        probs[i] = p - (p >> MOVE)
        bit = 1
    while dt[0] < TOP:
        dt[0] <<= 8
        dt[1] = (dt[1] << 8) | _next_byte(dt, inp)
    return bit


@njit(cache=True)
def _dec_direct(dt, inp):
    dt[0] >>= 1
    bit = 0
    if dt[1] >= dt[0]:
        dt[1] -= dt[0]
        bit = 1
    while dt[0] < TOP:
        dt[0] <<= 8
        dt[1] = (dt[1] << 8) | _next_byte(dt, inp)
    return bit


# ------------------------------------------------------------- coefficient coder


@njit(cache=True)
def _nb_ctx(q, o, w, y, x):
    n = 0
    if x > 0:
        n += abs(q[o + y * w + x - 1])
    if y > 0:
        n += abs(q[o + (y - 1) * w + x])
    if n == 0:
        return 0
    return 1 if n <= 2 else 2


@njit(cache=True)
def _encode(q, offs, hs, ws, cls, nclass):
    out = np.empty(q.size * 8 + 1024, np.uint8)
    st = np.zeros(5, np.int64)
    st[1] = 0xFFFFFFFF
    st[3] = 1
    p_sig = np.full(nclass * NNB, PROB_INIT, np.int64)
    p_gt = np.full(nclass * NNB * NGT, PROB_INIT, np.int64)
    p_eg = np.full(nclass * NEG, PROB_INIT, np.int64)
    for b in range(offs.size):
        o, h, w, c0 = offs[b], hs[b], ws[b], cls[b]
        for y in range(h):
            for x in range(w):
                v = q[o + y * w + x]
                ctx = c0 * NNB + _nb_ctx(q, o, w, y, x)
                if v == 0:
                    _enc_bit(st, out, p_sig, ctx, 0)
                    continue
                _enc_bit(st, out, p_sig, ctx, 1)
                _enc_direct(st, out, 1 if v < 0 else 0)
                m = abs(v)
                k = 1
                while k <= NGT:
                    f = 1 if m > k else 0
                    _enc_bit(st, out, p_gt, ctx * NGT + k - 1, f)
                    if f == 0:
                        break
                    k += 1
                if m > NGT:
                    r = m - NGT  # >= 1
                    nb = 0
                    t = r
                    while t > 1:
                        t >>= 1
                        nb += 1
                    for i in range(nb):
                        _enc_bit(st, out, p_eg, c0 * NEG + min(i, NEG - 1), 1)
                    _enc_bit(st, out, p_eg, c0 * NEG + min(nb, NEG - 1), 0)
                    for i in range(nb - 1, -1, -1):
                        _enc_direct(st, out, (r >> i) & 1)
    for _ in range(5):
        _shift_low(st, out)
    return out[: st[4]].copy()


@njit(cache=True)
def _decode(inp, offs, hs, ws, cls, nclass, total):
    q = np.zeros(total, np.int64)
    dt = np.zeros(3, np.int64)
    dt[0] = 0xFFFFFFFF
    for _ in range(5):
        dt[1] = (dt[1] << 8) | _next_byte(dt, inp)
    p_sig = np.full(nclass * NNB, PROB_INIT, np.int64)
    p_gt = np.full(nclass * NNB * NGT, PROB_INIT, np.int64)
    p_eg = np.full(nclass * NEG, PROB_INIT, np.int64)
    for b in range(offs.size):
        o, h, w, c0 = offs[b], hs[b], ws[b], cls[b]
        for y in range(h):
            for x in range(w):
                ctx = c0 * NNB + _nb_ctx(q, o, w, y, x)
                if _dec_bit(dt, inp, p_sig, ctx) == 0:
                    continue
                neg = _dec_direct(dt, inp)
                m = 1
                while m <= NGT:
                    if _dec_bit(dt, inp, p_gt, ctx * NGT + m - 1) == 0:
                        break
                    m += 1
                if m > NGT:
                    nb = 0
                    while _dec_bit(dt, inp, p_eg, c0 * NEG + min(nb, NEG - 1)) == 1:
                        nb += 1
                    r = 1
                    for _ in range(nb):
                        r = (r << 1) | _dec_direct(dt, inp)
                    m = NGT + r
                q[o + y * w + x] = -m if neg else m
    return q


# ---------------------------------------------------------------------- public


def _layout(shapes):
    hs = np.array([s[0] for s in shapes], np.int64)
    ws = np.array([s[1] for s in shapes], np.int64)
    sizes = hs * ws
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    return offs, hs, ws, int(sizes.sum())


def encode_bands(bands: list[np.ndarray], classes: list[int]) -> bytes:
    """Entropy-code integer subbands. classes[i] selects band i's context set."""
    offs, hs, ws, _ = _layout([b.shape for b in bands])
    q = np.concatenate([b.ravel() for b in bands]).astype(np.int64)
    cls = np.asarray(classes, np.int64)
    return _encode(q, offs, hs, ws, cls, int(cls.max()) + 1).tobytes()


def decode_bands(data: bytes, shapes: list[tuple[int, int]], classes: list[int]) -> list[np.ndarray]:
    offs, hs, ws, total = _layout(shapes)
    cls = np.asarray(classes, np.int64)
    q = _decode(np.frombuffer(data, np.uint8), offs, hs, ws, cls, int(cls.max()) + 1, total)
    return [q[o : o + h * w].reshape(h, w) for o, h, w in zip(offs, hs, ws)]
