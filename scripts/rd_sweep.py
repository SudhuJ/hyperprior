"""Rate-distortion sweep on Kodak: our codecs + Pillow baselines -> results/rd_kodak.csv.

Every rate is the size of a real bitstream. For our codecs the reconstruction is
always produced by decoding that bitstream, never by a shortcut.
"""

import argparse
import csv
import io
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from rdgap.codec import Config, decode, encode
from rdgap.metrics import bpp, psnr

ROOT = Path(__file__).resolve().parents[1]
STEPS = [3, 4, 6, 8, 11, 16, 22, 32, 45, 64, 90]


def ours(name, transform, param, chroma, deadzone):
    def run(img):
        for s in STEPS:
            data = encode(img, Config(transform, param, s, chroma, deadzone))
            yield name, s, len(data), decode(data)

    return run


def pillow(name, fmt, key, values, **kw):
    def run(img):
        for v in values:
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format=fmt, **{key: v}, **kw)
            rec = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
            yield name, v, buf.tell(), rec

    return run


def j2k(img):
    # quality_layers is a compression ratio; 24 bpp source -> target bpp = 24 / ratio
    for target in [0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        buf = io.BytesIO()
        # mct=1 is essential: Pillow defaults to no colour transform, which codes R, G, B
        # independently and costs ~4 dB on Kodak.
        Image.fromarray(img).save(
            buf, format="JPEG2000", quality_mode="rates", quality_layers=[24.0 / target], irreversible=True, mct=1
        )
        rec = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        yield "jpeg2000", target, buf.tell(), rec


def codecs(chroma, deadzone):
    q = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
    return [
        ours("ours-dct8", "dct", 8, chroma, deadzone),
        ours("ours-cdf97", "cdf97", 5, chroma, deadzone),
        pillow("jpeg-420", "JPEG", "quality", q, subsampling=2),
        pillow("jpeg-444", "JPEG", "quality", q, subsampling=0),
        j2k,
        pillow("webp", "WEBP", "quality", q, method=6),
        pillow("avif", "AVIF", "quality", q),
    ]


def run_image(args):
    path, chroma, deadzone, only = args
    img = np.asarray(Image.open(path).convert("RGB"))
    h, w = img.shape[:2]
    rows = []
    for codec in codecs(chroma, deadzone):
        for name, param, nbytes, rec in codec(img):
            if only and name not in only:
                break
            rows.append((path.stem, name, param, bpp(nbytes, h, w), psnr(img, rec)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=24)
    ap.add_argument("--chroma", type=float, default=1.0, help="chroma step multiplier for our codecs")
    ap.add_argument("--deadzone", type=float, default=0.0)
    ap.add_argument("--only", nargs="*", help="restrict to these codec names")
    ap.add_argument("--out", default="results/rd_kodak.csv")
    a = ap.parse_args()

    paths = sorted((ROOT / "data" / "kodak").glob("kodim*.png"))[: a.images]
    if not paths:
        raise SystemExit("no images: run scripts/get_kodak.py first")
    with Pool() as pool:
        rows = [r for rs in pool.imap(run_image, [(p, a.chroma, a.deadzone, a.only) for p in paths]) for r in rs]
    out = ROOT / a.out
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        csv.writer(f).writerows([("image", "codec", "param", "bpp", "psnr"), *rows])
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
