"""Aggregate results/rd_kodak.csv -> RD plot + BD-rate table (results/summary.md).

Aggregation: mean bpp and mean PSNR over images at equal codec parameter
(the 'lambda-aggregation' used for PSNR in Balle et al., 2018).
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rdgap.metrics import bd_psnr, bd_rate

ROOT = Path(__file__).resolve().parents[1]
STYLE = {  # ours solid and bold; baselines thinner, dashed
    "ours-cdf97": dict(color="#1f5fbf", lw=2.4, marker="o"),
    "ours-dct8": dict(color="#d0612b", lw=2.4, marker="s"),
    "jpeg-420": dict(color="#555555", ls="--", marker="."),
    "jpeg-444": dict(color="#999999", ls="--", marker="."),
    "jpeg2000": dict(color="#2a9d6f", ls="--", marker="."),
    "webp": dict(color="#9b59b6", ls="--", marker="."),
    "avif": dict(color="#c0392b", ls="--", marker="."),
}


def load(path, lo, hi):
    acc = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            acc[r["codec"]][float(r["param"])].append((float(r["bpp"]), float(r["psnr"])))
    curves = {}
    for codec, by_param in acc.items():
        pts = np.array([np.mean(v, axis=0) for v in by_param.values()])
        pts = pts[np.argsort(pts[:, 0])]
        pts = pts[(pts[:, 0] >= lo) & (pts[:, 0] <= hi)]
        if len(pts) >= 4:
            curves[codec] = pts
    return curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/rd_kodak.csv")
    ap.add_argument("--ref", default="jpeg-420")
    ap.add_argument("--min-bpp", type=float, default=0.1)
    ap.add_argument("--max-bpp", type=float, default=2.0)
    a = ap.parse_args()

    curves = load(ROOT / a.csv, a.min_bpp, a.max_bpp)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, pts in sorted(curves.items(), key=lambda kv: -kv[1][:, 1].mean()):
        ax.plot(pts[:, 0], pts[:, 1], label=name, ms=4, **STYLE.get(name, {}))
    ax.set(xlabel="bits per pixel", ylabel="PSNR RGB (dB)", title="Kodak (24 images), mean over images")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    png = ROOT / "results" / "rd_kodak_psnr.png"
    fig.savefig(png, dpi=150)

    ref = curves[a.ref]
    lines = [
        f"| codec | BD-rate vs {a.ref} | BD-PSNR vs {a.ref} |",
        "|---|---:|---:|",
    ]
    for name, pts in sorted(curves.items(), key=lambda kv: bd_rate(ref[:, 0], ref[:, 1], kv[1][:, 0], kv[1][:, 1])):
        br = bd_rate(ref[:, 0], ref[:, 1], pts[:, 0], pts[:, 1])
        bp = bd_psnr(ref[:, 0], ref[:, 1], pts[:, 0], pts[:, 1])
        lines.append(f"| {name} | {br:+.1f}% | {bp:+.2f} dB |")
    table = "\n".join(lines)
    (ROOT / "results" / "summary.md").write_text(
        f"Kodak, {a.min_bpp}-{a.max_bpp} bpp, PSNR RGB. Negative BD-rate = fewer bits at equal quality.\n\n{table}\n"
    )
    print(table)
    print("plot ->", png)


if __name__ == "__main__":
    main()
