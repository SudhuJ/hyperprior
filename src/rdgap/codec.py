"""Classical transform codec: YCbCr -> transform -> uniform quantiser -> range coder.

Bitstream = 16-byte header + range-coded payload. Rates are always measured
from len(bitstream), header included, never estimated.
"""

import struct
from dataclasses import dataclass

import numpy as np

from .color import rgb_to_ycbcr, ycbcr_to_rgb
from .entropy import decode_bands, encode_bands
from .transforms import Transform, make_transform

MAGIC = b"RDG1"
_HDR = struct.Struct("<4sHHBBff")  # magic, H, W, transform id, param, step, chroma_mult
_TIDS = {"dct": 0, "cdf97": 1}
_TNAMES = {v: k for k, v in _TIDS.items()}


@dataclass(frozen=True)
class Config:
    transform: str = "cdf97"  # "dct" or "cdf97"
    param: int = 5  # DCT block size, or number of wavelet levels
    step: float = 16.0  # quantiser step for luma, in gain-normalised coefficient units
    chroma_mult: float = 1.0  # chroma step = step * chroma_mult
    deadzone: float = 0.0  # rounding offset: q = sign(c) * floor(|c|/step + 0.5 - deadzone)


def quantise(c: np.ndarray, step: float, deadzone: float = 0.0) -> np.ndarray:
    return (np.sign(c) * np.floor(np.abs(c) / step + 0.5 - deadzone)).astype(np.int64)


def dequantise(q: np.ndarray, step: float) -> np.ndarray:
    return q * step


def _pad(x: np.ndarray, m: int) -> np.ndarray:
    h, w = x.shape[:2]
    return np.pad(x, ((0, -h % m), (0, -w % m), (0, 0)), mode="edge")


def _contexts(t: Transform, shape) -> tuple[list, list, list]:
    """Band shapes, context class and channel index for all 3 channels, in coding order."""
    shapes = t.band_shapes(*shape)
    nb = len(shapes)
    all_shapes, classes, chan = [], [], []
    for c in range(3):
        all_shapes += shapes
        classes += [c * nb + i for i in range(nb)]
        chan += [c] * nb
    return all_shapes, classes, chan


def encode(rgb: np.ndarray, cfg: Config) -> bytes:
    h, w = rgb.shape[:2]
    t = make_transform(cfg.transform, cfg.param)
    ycc = _pad(rgb_to_ycbcr(rgb), t.block)
    # The header stores float32; quantise with exactly what the decoder will read.
    step0, cm = float(np.float32(cfg.step)), float(np.float32(cfg.chroma_mult))
    bands = []
    for c in range(3):
        step = step0 * (cm if c else 1.0)
        bands += [quantise(b, step, cfg.deadzone) for b in t.forward(ycc[..., c])]
    _, classes, _ = _contexts(t, ycc.shape[:2])
    hdr = _HDR.pack(MAGIC, h, w, _TIDS[cfg.transform], cfg.param, step0, cm)
    return hdr + encode_bands(bands, classes)


def decode(data: bytes) -> np.ndarray:
    magic, h, w, tid, param, step, cm = _HDR.unpack_from(data)
    if magic != MAGIC:
        raise ValueError("not an rdgap bitstream")
    t = make_transform(_TNAMES[tid], param)
    hp, wp = h + (-h % t.block), w + (-w % t.block)
    shapes, classes, chan = _contexts(t, (hp, wp))
    q = decode_bands(data[_HDR.size :], shapes, classes)
    nb = len(shapes) // 3
    ycc = np.empty((hp, wp, 3))
    for c in range(3):
        s = step * (cm if c else 1.0)
        ycc[..., c] = t.inverse([dequantise(b, s) for b in q[c * nb : (c + 1) * nb]])
    rgb = ycbcr_to_rgb(ycc[:h, :w])
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
