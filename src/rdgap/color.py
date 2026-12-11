"""RGB <-> YCbCr (ITU-R BT.601 full range, as in JFIF), with all channels centred on 0."""

import numpy as np

_RGB2YCC = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168735892, -0.331264108, 0.5],
        [0.5, -0.418687589, -0.081312411],
    ]
)
_YCC2RGB = np.linalg.inv(_RGB2YCC)


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """uint8/float HxWx3 RGB in [0, 255] -> float HxWx3 YCbCr, every channel zero-centred."""
    ycc = rgb.astype(np.float64) @ _RGB2YCC.T
    ycc[..., 0] -= 128.0
    return ycc


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    """Inverse of rgb_to_ycbcr; returns float RGB (not clipped or rounded)."""
    x = ycc.copy()
    x[..., 0] += 128.0
    return x @ _YCC2RGB.T
