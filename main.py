"""Astral Age Sprint entry.

The video (video.mp4) and its still sheet (keyframes.jpg) are built offline by
make_video.py. This program is what the sandbox runs: it hands the judge the
sheet by copying it to /output/entry.png and printing that path.
"""

import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")


def main() -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "entry.png")
    shutil.copyfile(os.path.join(HERE, "keyframes.jpg"), out)
    print(out)
    return out


if __name__ == "__main__":
    main()
