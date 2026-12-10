"""Analyse keyframes.jpg: per-panel brightness, contrast, hue and uniqueness.

The judge sees only this sheet, so measure what it can see: each panel's
mean luminance, its spread, its dominant hue, and how different it is from
its neighbours (a sheet of eight near-identical panels uses the runtime badly).

Usage: python3 analyse_sheet.py [keyframes.jpg]
"""

import sys

import numpy as np
from PIL import Image

PATH = sys.argv[1] if len(sys.argv) > 1 else "keyframes.jpg"
PANEL_W, PANEL_H, PAD = 248, 441, 4


def main():
    im = Image.open(PATH).convert("RGB")
    a = np.asarray(im, np.float32) / 255.0
    print("sheet: %dx%d" % im.size)
    print("file: %d bytes" % len(open(PATH, "rb").read()))

    panels = []
    for i in range(8):
        col, row = i % 4, i // 4
        x0 = col * (PANEL_W + PAD)
        y0 = row * (PANEL_H + PAD)
        p = a[y0:y0 + PANEL_H, x0:x0 + PANEL_W]
        panels.append(p)

    for i, p in enumerate(panels):
        lum = p @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        mean = lum.mean()
        std = lum.std()
        p99 = np.percentile(lum, 99)
        rgb = p.reshape(-1, 3).mean(0)
        hue = ""
        r, g, b = rgb
        if b > r and b > g:
            hue = "violet/blue"
        elif r > g and g > b:
            hue = "warm/orange"
        elif g > r:
            hue = "green/cyan"
        elif r > b:
            hue = "magenta/rose"
        print("panel %d: mean %.3f  std %.3f  p99 %.3f  rgb(%.2f %.2f %.2f) %s"
              % (i, mean, std, p99, r, g, b, hue))

    diffs = []
    for i in range(7):
        diffs.append(float(np.abs(panels[i] - panels[i + 1]).mean()))
    print("neighbour mean abs diff: " + " ".join("%.3f" % d for d in diffs))
    print("mean neighbour diff: %.3f" % float(np.mean(diffs)))

    lum_all = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    print("whole sheet: mean %.3f std %.3f" % (lum_all.mean(), lum_all.std()))

    # fraction of near-black pixels per panel (how much of the frame is empty)
    for i, p in enumerate(panels):
        lum = p @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        print("panel %d dark share (lum<0.05): %.2f  bright share (>0.6): %.3f"
              % (i, float((lum < 0.05).mean()), float((lum > 0.6).mean())))


if __name__ == "__main__":
    main()
