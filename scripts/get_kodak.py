"""Download the 24-image Kodak Lossless True Color suite into data/kodak/."""

import sys
import urllib.request
from pathlib import Path

URL = "https://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"
OUT = Path(__file__).resolve().parents[1] / "data" / "kodak"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for i in range(1, 25):
        dst = OUT / f"kodim{i:02d}.png"
        if dst.exists():
            continue
        req = urllib.request.Request(URL.format(i), headers={"User-Agent": "rdgap-dataset-fetch"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            sys.exit(f"{dst.name}: response is not a PNG, aborting")
        dst.write_bytes(data)
        print("fetched", dst.name)
    print(f"{len(list(OUT.glob('*.png')))} images in {OUT}")


if __name__ == "__main__":
    main()
