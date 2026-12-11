"""Distortion/rate metrics and Bjontegaard deltas."""

import numpy as np


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    """PSNR over all pixels and channels (the 'PSNR RGB' reported on Kodak)."""
    m = mse(a, b)
    return float("inf") if m == 0 else 10.0 * np.log10(peak**2 / m)


def bpp(nbytes: int, h: int, w: int) -> float:
    return 8.0 * nbytes / (h * w)


def _bd_integral(x, y, lo, hi):
    p = np.polyfit(x, y, 3)
    P = np.polyint(p)
    return (np.polyval(P, hi) - np.polyval(P, lo)) / (hi - lo)


def bd_rate(r_ref, d_ref, r_test, d_test) -> float:
    """Average % bitrate change of test vs ref at equal quality (negative = test is better).

    Standard Bjontegaard (VCEG-M33): cubic fit of log-rate as a function of PSNR,
    integrated over the overlapping PSNR interval.
    """
    lr_ref, lr_test = np.log(r_ref), np.log(r_test)
    lo = max(np.min(d_ref), np.min(d_test))
    hi = min(np.max(d_ref), np.max(d_test))
    if hi <= lo:
        raise ValueError("curves do not overlap in quality")
    diff = _bd_integral(d_test, lr_test, lo, hi) - _bd_integral(d_ref, lr_ref, lo, hi)
    return float((np.exp(diff) - 1.0) * 100.0)


def bd_psnr(r_ref, d_ref, r_test, d_test) -> float:
    """Average PSNR gain (dB) of test vs ref at equal rate."""
    lr_ref, lr_test = np.log(r_ref), np.log(r_test)
    lo = max(np.min(lr_ref), np.min(lr_test))
    hi = min(np.max(lr_ref), np.max(lr_test))
    if hi <= lo:
        raise ValueError("curves do not overlap in rate")
    return float(_bd_integral(lr_test, d_test, lo, hi) - _bd_integral(lr_ref, d_ref, lo, hi))
