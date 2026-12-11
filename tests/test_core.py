import numpy as np
import pytest

from rdgap.codec import Config, decode, dequantise, encode, quantise
from rdgap.color import rgb_to_ycbcr, ycbcr_to_rgb
from rdgap.entropy import decode_bands, encode_bands
from rdgap.metrics import bd_rate, psnr
from rdgap.transforms import BlockDCT, CDF97, dct_matrix

rng = np.random.default_rng(0)


def _test_image(h=64, w=96):
    """Smooth gradients + an edge + noise, so every band has some content."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x * 2.0, y * 3.0, 128 + 60 * np.sin(x / 5.0) * np.cos(y / 7.0)], -1)
    img[h // 2 :, w // 3 :] += 40
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ transforms


def test_dct_matrix_orthonormal():
    c = dct_matrix(8)
    assert np.allclose(c @ c.T, np.eye(8))


@pytest.mark.parametrize("t", [BlockDCT(8), BlockDCT(4), CDF97(1), CDF97(3), CDF97(5)])
def test_perfect_reconstruction(t):
    x = rng.normal(size=(128, 96))
    bands = t.forward(x)
    assert [b.shape for b in bands] == t.band_shapes(*x.shape)
    assert np.allclose(t.inverse(bands), x, atol=1e-9)


def test_dct_preserves_energy():
    x = rng.normal(size=(64, 64))
    assert np.isclose(sum((b**2).sum() for b in BlockDCT(8).forward(x)), (x**2).sum())


def test_cdf97_normalised_bands_have_unit_synthesis_gain():
    t = CDF97(4)
    shapes = t.band_shapes(256, 256)
    for k, (h, w) in enumerate(shapes):
        bands = [np.zeros(s) for s in shapes]
        bands[k][h // 2, w // 2] = 1.0
        assert np.isclose(np.linalg.norm(t.inverse(bands)), 1.0, rtol=1e-6)


def test_color_roundtrip():
    rgb = rng.integers(0, 256, (16, 16, 3))
    assert np.allclose(ycbcr_to_rgb(rgb_to_ycbcr(rgb)), rgb)


# ---------------------------------------------------------------- entropy coder


def test_entropy_roundtrip_with_escapes():
    shapes = [(5, 7), (16, 16), (1, 1), (32, 8)]
    # Laplacian-ish with plenty of zeros, plus some huge values to hit the Exp-Golomb escape.
    bands = [np.rint(rng.laplace(0, 3, s)).astype(np.int64) for s in shapes]
    bands[1][3, 4] = 100_000
    bands[1][5, 5] = -70_000
    bands[3][:] = 0
    classes = [0, 1, 1, 2]
    data = encode_bands(bands, classes)
    out = decode_bands(data, shapes, classes)
    for a, b in zip(bands, out):
        assert np.array_equal(a, b)


def test_entropy_all_zero_is_tiny():
    shapes = [(64, 64)] * 4
    data = encode_bands([np.zeros(s, np.int64) for s in shapes], [0] * 4)
    assert len(data) < 64
    assert all(not b.any() for b in decode_bands(data, shapes, [0] * 4))


def test_entropy_close_to_empirical_entropy():
    """On i.i.d. 0/1 data the coder should be within a few % of the entropy plus sign bits.

    Each nonzero also pays a bypass sign bit and a (quickly learned, ~0-cost) |q|>1 flag.
    """
    p = 0.1
    bits = (rng.random(200_000) < p).astype(np.int64).reshape(400, 500)
    data = encode_bands([bits], [0])
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p)) * bits.size
    ideal = h + bits.sum()  # + 1 sign bit per nonzero
    assert ideal < 8 * len(data) < 1.03 * ideal


# ------------------------------------------------------------------------ codec


@pytest.mark.parametrize("cfg", [Config("dct", 8, 10.0, 1.5), Config("cdf97", 3, 10.0, 1.5, 0.2)])
def test_codec_bitstream_matches_direct_reconstruction(cfg):
    """decode(encode(x)) must equal quantise -> dequantise -> inverse, done without the coder."""
    from rdgap.transforms import make_transform

    img = _test_image(60, 90)  # not a multiple of the block size: exercises padding
    rec = decode(encode(img, cfg))
    t = make_transform(cfg.transform, cfg.param)
    ycc = np.pad(rgb_to_ycbcr(img), ((0, -60 % t.block), (0, -90 % t.block), (0, 0)), mode="edge")
    out = np.empty_like(ycc)
    for c in range(3):
        s = float(np.float32(cfg.step)) * (float(np.float32(cfg.chroma_mult)) if c else 1.0)
        out[..., c] = t.inverse([dequantise(quantise(b, s, cfg.deadzone), s) for b in t.forward(ycc[..., c])])
    ref = np.clip(np.rint(ycbcr_to_rgb(out[:60, :90])), 0, 255).astype(np.uint8)
    assert np.array_equal(rec, ref)


@pytest.mark.parametrize("transform,param", [("dct", 8), ("cdf97", 4)])
def test_rate_and_quality_are_monotone_in_step(transform, param):
    img = _test_image(128, 128)
    sizes, quality = [], []
    for step in [2.0, 8.0, 32.0]:
        data = encode(img, Config(transform, param, step))
        sizes.append(len(data))
        quality.append(psnr(img, decode(data)))
    assert sizes[0] > sizes[1] > sizes[2]
    assert quality[0] > quality[1] > quality[2]
    assert quality[0] > 40


# ----------------------------------------------------------------------- metrics


def test_bd_rate():
    r = np.array([0.25, 0.5, 1.0, 2.0])
    d = np.array([28.0, 31.0, 34.0, 37.0])
    assert abs(bd_rate(r, d, r, d)) < 1e-9
    assert np.isclose(bd_rate(r, d, 0.9 * r, d), -10.0)
