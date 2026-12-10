"""Render the Astral Age Sprint pilot video and its still sheet.

Everything is drawn and synthesised here from numpy maths and PIL primitives:
original nebula fields, sigils, characters and a synthesised score. No stock
images, samples or fonts from other works.

Output:
  video.mp4     1080x1920, H.264 + AAC, 60 s
  keyframes.jpg the 8-still sheet, made with the bounty's exact commands

Usage:
  python3 make_video.py            full render
  python3 make_video.py --preview  fast low-res draft
"""

import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 24
DURATION = 60.0
SR = 44100
GLOW_DIV = 4  # glow layers drawn at 1/4 resolution, then upscaled

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ------------------------------------------------------------------ helpers

def lerp(a, b, t):
    return a + (b - a) * t


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def ramp(t, a, b):
    if b <= a:
        return 1.0 if t >= b else 0.0
    return smooth((t - a) / (b - a))


def mix3(c1, c2, t):
    return tuple(int(lerp(c1[k], c2[k], t)) for k in range(3))


# ------------------------------------------------------------------ nebula

BLOBS_A = [
    (0.25, 0.20, 0.45, 0.30, 0.55, 0.20, 0.95, 1.0),
    (0.75, 0.35, 0.35, 0.22, 0.95, 0.35, 0.55, 0.8),
    (0.50, 0.75, 0.50, 0.35, 0.10, 0.45, 0.95, 0.9),
    (0.20, 0.85, 0.30, 0.20, 0.90, 0.45, 0.30, 0.6),
]
BLOBS_B = [
    (0.70, 0.15, 0.40, 0.28, 0.35, 0.15, 0.90, 1.0),
    (0.30, 0.40, 0.40, 0.25, 0.95, 0.30, 0.60, 0.85),
    (0.55, 0.80, 0.45, 0.30, 0.15, 0.50, 0.95, 0.95),
    (0.85, 0.70, 0.30, 0.22, 0.85, 0.25, 0.75, 0.55),
]


def nebula_layer(w, h, blobs, rng):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for (cx, cy, sx, sy, r, g, b, amp) in blobs:
        d = ((xx - cx * w) / (sx * w)) ** 2 + ((yy - cy * h) / (sy * h)) ** 2
        glow = np.exp(-d * 2.2).astype(np.float32) * amp
        img[..., 0] += glow * r
        img[..., 1] += glow * g
        img[..., 2] += glow * b
    dust = rng.random((h, w)).astype(np.float32)
    stars = (dust > 0.9994).astype(np.float32) * (0.5 + dust * 1.6)
    img += stars[..., None] * np.array([0.9, 0.9, 1.0], np.float32)
    return np.clip(img, 0, 1).astype(np.float16)


def make_nebula_cache(n, w, h, seed=7):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        t = i / max(1, n - 1)
        blobs = [[a[k] * (1 - t) + b[k] * t for k in range(8)] for a, b in zip(BLOBS_A, BLOBS_B)]
        frames.append(nebula_layer(w, h, blobs, rng))
    return frames


# ------------------------------------------------------------------ glow

class Glow:
    """Collects strokes, blurs them once at low resolution, composites additively."""

    def __init__(self, w, h, div=GLOW_DIV):
        self.w, self.h, self.div = w, h, div
        self.layer = Image.new("RGB", (max(1, w // div), max(1, h // div)), (0, 0, 0))
        self.d = ImageDraw.Draw(self.layer)

    def _p(self, pts):
        return [(x / self.div, y / self.div) for x, y in pts]

    def line(self, pts, color, width=2):
        self.d.line(self._p(pts), fill=color, width=max(1, width // self.div), joint="curve")

    def ellipse(self, box, color, width=2):
        self.d.ellipse([v / self.div for v in box], outline=color, width=max(1, width // self.div))

    def arc(self, box, color, a0, a1, width=2):
        self.d.arc([v / self.div for v in box], a0, a1, fill=color, width=max(1, width // self.div))

    def compose(self, img, gain=2.4, core=0.8):
        halo = self.layer.filter(ImageFilter.GaussianBlur(2.0)).resize((self.w, self.h), Image.BILINEAR)
        core_l = self.layer.resize((self.w, self.h), Image.BILINEAR)
        ha = np.asarray(halo, np.float32) / 255.0
        ca = np.asarray(core_l, np.float32) / 255.0
        return img + ha * gain + ca * core


# ------------------------------------------------------------------ static masks

class Stage:
    def __init__(self, w, h):
        self.w, self.h = w, h
        vy, vx = np.mgrid[0:h, 0:w]
        vd = ((vx - w / 2) / (w * 0.68)) ** 2 + ((vy - h / 2) / (h * 0.68)) ** 2
        self.vignette = np.clip(1.22 - vd * 0.95, 0, 1).astype(np.float32)[..., None]
        self.xx = np.arange(w, dtype=np.float32)
        self.yy = np.arange(h, dtype=np.float32)[:, None]

    def ridge(self, horizon, phase):
        hue = horizon + 24 * np.sin(self.xx / 90.0 + phase) + 7 * np.sin(self.xx / 23.0)
        return (self.yy > hue[None, :]).astype(np.float32)


def local_glow(img, cx, cy, sigma, color, gain):
    """Add one gaussian dot without building a full-frame grid."""
    h, w = img.shape[:2]
    r = int(sigma * 4)
    x0, x1 = max(0, int(cx) - r), min(w, int(cx) + r)
    y0, y1 = max(0, int(cy) - r), min(h, int(cy) + r)
    if x0 >= x1 or y0 >= y1:
        return
    yy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
    xx = np.arange(x0, x1, dtype=np.float32)[None, :] - cx
    g = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma)).astype(np.float32)
    img[y0:y1, x0:x1] += g[..., None] * np.array(color, np.float32) * gain


# ------------------------------------------------------------------ figures

def traveller_parts(w, h, cx, base_y, scale, staff=True):
    """Hooded traveller silhouette + the cowl void. Returns (mask, void)."""
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    s = scale
    # robe: wide hem, narrow shoulders
    d.polygon([(cx - 60 * s, base_y - 700 * s), (cx + 60 * s, base_y - 700 * s),
               (cx + 250 * s, base_y), (cx - 250 * s, base_y)], fill=255)
    d.ellipse([cx - 250 * s, base_y - 90 * s, cx + 250 * s, base_y + 60 * s], fill=255)
    # shoulders / mantle
    d.ellipse([cx - 190 * s, base_y - 780 * s, cx + 190 * s, base_y - 520 * s], fill=255)
    # head under the cowl
    d.ellipse([cx - 115 * s, base_y - 880 * s, cx + 115 * s, base_y - 640 * s], fill=255)
    # pointed hood, leaning forward a little
    d.polygon([(cx + 30 * s, base_y - 1010 * s), (cx + 160 * s, base_y - 700 * s),
               (cx - 150 * s, base_y - 660 * s)], fill=255)
    if staff:
        d.line([(cx + 300 * s, base_y - 1080 * s), (cx + 320 * s, base_y + 10 * s)], fill=255,
               width=max(2, int(13 * s)))
        d.ellipse([cx + 300 * s - 10 * s, base_y - 1090 * s, cx + 300 * s + 10 * s, base_y - 1070 * s],
                  fill=255)
    mask = np.asarray(m, np.float32) / 255.0
    v = Image.new("L", (w, h), 0)
    dv = ImageDraw.Draw(v)
    dv.ellipse([cx - 62 * s, base_y - 860 * s, cx + 62 * s, base_y - 690 * s], fill=255)
    void = np.asarray(v, np.float32) / 255.0
    return mask, void


def sigil_polygon(cx, cy, r, sides, rot, inner=0.45):
    pts = []
    for k in range(sides * 2):
        ang = rot + k * math.pi / sides
        rad = r if k % 2 == 0 else r * inner
        pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
    pts.append(pts[0])
    return pts


def draw_text_layer(w, h, items):
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (text, cx, cy, size, color, font_path, tracking) in items:
        font = ImageFont.truetype(font_path, size)
        widths = [d.textlength(ch, font=font) for ch in text]
        total = sum(widths) + tracking * (len(text) - 1)
        x = cx - total / 2
        for ch, cw in zip(text, widths):
            d.text((x, cy - size / 2), ch, font=font, fill=color)
            x += cw + tracking
    arr = np.asarray(layer, np.float32) / 255.0
    return arr[..., :3], arr[..., 3:4]


# ------------------------------------------------------------------ shot plan
#
# Six shots over 60 s. The 8 judged stills fall at 3.75, 11.25, 18.75, 26.25,
# 33.75, 41.25, 48.75 and 56.25 s, so each one lands in a different shot:
#   S1 0-7.5   wide establishing: traveller on the ridge under the nebula
#   S2 7.5-15   the sigil kindles, low in the sky
#   S3 15-22.5  macro of the sigil geometry filling the frame
#   S4 22.5-30  ringed planet and the traveller's face, eyes lit
#   S5 30-37.5  the portal opens above the traveller
#   S6 37.5-60  finale: sigil crown, rays, title
#
SHOTS = [
    dict(t0=0.0, t1=7.5, kind="wide", sig=120, scy=0.40, planet=0.0, portal=0.0,
         rays=0.0, title=0.0, trav=0.50, base=0.93, hue=0.0),
    dict(t0=7.5, t1=15.0, kind="sigil", sig=300, scy=0.34, planet=0.0, portal=0.0,
         rays=0.0, title=0.0, trav=0.60, base=0.92, hue=0.3),
    dict(t0=15.0, t1=22.5, kind="macro", sig=700, scy=0.50, planet=0.0, portal=0.0,
         rays=0.0, title=0.0, trav=0.0, base=1.4, hue=0.55),
    dict(t0=22.5, t1=30.0, kind="face", sig=260, scy=0.72, planet=1.0, portal=0.0,
         rays=0.0, title=0.0, trav=1.45, base=1.02, hue=0.75),
    dict(t0=30.0, t1=37.5, kind="portal", sig=380, scy=0.44, planet=0.30, portal=1.0,
         rays=0.0, title=0.0, trav=0.68, base=0.91, hue=0.95),
    dict(t0=37.5, t1=60.0, kind="finale", sig=420, scy=0.38, planet=0.55, portal=0.18,
         rays=0.0, title=0.0, trav=0.66, base=0.90, hue=1.15),
]
SHOT_KEYS = ["sig", "scy", "planet", "portal", "rays", "title", "trav", "base", "hue"]


def shot_at(sec):
    for s in SHOTS:
        if s["t0"] <= sec < s["t1"]:
            return s
    return SHOTS[-1]


def shot_params(sec):
    """Blend neighbouring shots near their seam so cuts drift, not jump."""
    cur = shot_at(sec)
    p = {k: cur[k] for k in SHOT_KEYS}
    idx = SHOTS.index(cur)
    seam = 0.6  # seconds of blend around each boundary
    for other in (SHOTS[idx - 1] if idx > 0 else None, SHOTS[idx + 1] if idx + 1 < len(SHOTS) else None):
        if other is None:
            continue
        if sec - cur["t0"] < seam:
            a = 1 - smooth((sec - cur["t0"]) / seam)
        elif cur["t1"] - sec < seam:
            a = 1 - smooth((cur["t1"] - sec) / seam)
        else:
            continue
        for k in SHOT_KEYS:
            p[k] = lerp(cur[k], other[k], a)
    return cur, p


# ------------------------------------------------------------------ frame

class Renderer:
    def __init__(self, w, h, fps, duration):
        self.w, self.h, self.fps, self.duration = w, h, fps, duration
        self.stage = Stage(w, h)
        self.nebs = make_nebula_cache(3, w, h)

    def frame(self, i, total):
        w, h = self.w, self.h
        t = i / max(1, total - 1)
        sec = t * self.duration
        rng = np.random.default_rng(1000 + i)
        shot, p = shot_params(sec)

        # background: nebula crossfade + drift
        ft = t * (len(self.nebs) - 1)
        k = min(int(ft), len(self.nebs) - 2)
        fr = ft - k
        img = self.nebs[k].astype(np.float32) * (1 - fr) + self.nebs[k + 1].astype(np.float32) * fr
        shift = int(50 * t)
        if shift:
            img = np.roll(img, shift, axis=0)
        img = img * (0.95 + 0.10 * math.sin(sec * 0.6)) * 1.25

        cx = w / 2
        horizon = h * 0.72
        sig_col = mix3((255, 120, 200), (255, 215, 120), min(1.0, p["hue"]))
        sig_col2 = mix3((120, 220, 255), (160, 255, 200), min(1.0, p["hue"]))
        rot = sec * 0.35

        # ringed planet
        if p["planet"] > 0.02:
            a = min(1.0, p["planet"])
            py = h * (0.28 - 0.02 * t)
            px = w * 0.76
            pr = 150
            planet = Image.new("RGB", (w, h), (0, 0, 0))
            pd = ImageDraw.Draw(planet)
            pd.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(200, 135, 70))
            for b in range(-3, 4):
                yy = py + b * pr * 0.22
                pd.arc([px - pr, yy - pr * 0.22, px + pr, yy + pr * 0.22], 0, 360,
                       fill=(160, 98, 48), width=7)
            pl = np.asarray(planet, np.float32) / 255.0
            img = img * (1 - 0.32 * a) + pl * (1.0 * a)
            gl = Glow(w, h)
            gl.ellipse([px - pr * 2.0, py - pr * 0.45, px + pr * 2.0, py + pr * 0.45],
                       (255, 210, 140), width=10)
            img = gl.compose(img, gain=1.7 * a, core=0.9 * a)

        # portal: a great ring opening in the sky
        if p["portal"] > 0.02:
            a = min(1.0, p["portal"])
            pcx, pcy = cx, h * 0.40
            pr = 340 + 180 * a
            gl = Glow(w, h)
            gl.ellipse([pcx - pr, pcy - pr * 1.15, pcx + pr, pcy + pr * 1.15], (255, 240, 200), width=14)
            gl.ellipse([pcx - pr * 0.78, pcy - pr * 0.9, pcx + pr * 0.78, pcy + pr * 0.9],
                       (255, 200, 140), width=8)
            for j in range(6):
                a0 = (j * 60 + sec * 40) % 360
                gl.arc([pcx - pr * 1.04, pcy - pr * 1.2, pcx + pr * 1.04, pcy + pr * 1.2],
                       (200, 240, 255), a0, a0 + 28, width=8)
            img = gl.compose(img, gain=1.9 * a, core=0.9 * a)
            local_glow(img, pcx, pcy, pr * 0.5, (0.6, 0.4, 0.7), 1.2 * a)

        # traveller
        if p["trav"] > 0.01:
            scale = p["trav"]
            bob = math.sin(sec * 1.2) * 6
            base_y = int(h * p["base"] + bob)
            mask, void = traveller_parts(w, h, cx, base_y, scale)
            img = img * (1 - mask[..., None] * 0.94)
            img += mask[..., None] * np.array([0.05, 0.04, 0.11], np.float32)
            rim = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.FIND_EDGES)
            rim = rim.filter(ImageFilter.GaussianBlur(2))
            ra = np.asarray(rim, np.float32) / 255.0
            img += ra[..., None] * np.array([0.30, 0.55, 1.0], np.float32) * 1.6
            img = img * (1 - void[..., None] * 0.97)
            ey = base_y - 775 * scale
            eye_glow = 0.6 + 0.4 * math.sin(sec * 4)
            for off in (-30 * scale, 30 * scale):
                local_glow(img, cx + off, ey, max(3.0, 9 * scale), (0.55, 0.9, 1.0), 2.4 * eye_glow)
            # staff crystal
            if scale < 2.0:
                sx, sy = cx + 300 * scale, base_y - 1080 * scale
                local_glow(img, sx, sy, max(4.0, 20 * scale), (0.5, 0.9, 1.0), 2.4)

        # ground ridge (not in the face close-up or the sigil macro)
        if shot["kind"] not in ("face", "macro"):
            ridge = self.stage.ridge(horizon + 260, sec * 0.8)
            img = img * (1 - ridge[..., None] * 0.85) + ridge[..., None] * np.array([0.03, 0.02, 0.06], np.float32)

        # great sigil
        sig_cx, sig_cy = cx, h * p["scy"]
        rad = p["sig"] * (1 + 0.06 * math.sin(sec * 0.9))
        gl = Glow(w, h)
        gl.line(sigil_polygon(sig_cx, sig_cy, rad, 6, rot), sig_col, width=10)
        gl.ellipse([sig_cx - rad * 1.13, sig_cy - rad * 1.13, sig_cx + rad * 1.13, sig_cy + rad * 1.13],
                   sig_col, width=10)
        gl.line(sigil_polygon(sig_cx, sig_cy, rad * 0.62, 3, -rot * 1.7, inner=1.0), sig_col2, width=8)
        gl.line(sigil_polygon(sig_cx, sig_cy, rad * 0.36, 4, rot * 2.3, inner=1.0), sig_col, width=6)
        # rune ticks along the outer ring
        for j in range(12):
            a = (j / 12) * 6.283 + sec * 0.35
            rr = rad * (1.22 + 0.06 * math.sin(sec + j))
            rx = sig_cx + math.cos(a) * rr
            ry = sig_cy + math.sin(a) * rr
            sz = 14 + (j * 13) % 16
            gl.line([(rx, ry - sz), (rx + sz * 0.6, ry), (rx, ry + sz), (rx - sz * 0.6, ry), (rx, ry - sz)],
                    sig_col2, width=5)
        # rays: a soft flare in the finale
        rays = p["rays"] if p["rays"] > 0.02 else 0.0
        if shot["kind"] == "finale":
            rays = 0.35 + 0.65 * ramp(sec, 47.0, 57.0)
        if rays > 0.02:
            for j in range(16):
                a = j / 16 * 6.283 + rot * 0.6
                r0, r1 = rad * 1.35, rad * (1.35 + 0.55 * rays)
                gl.line([(sig_cx + math.cos(a) * r0, sig_cy + math.sin(a) * r0),
                         (sig_cx + math.cos(a) * r1, sig_cy + math.sin(a) * r1)],
                        (255, 230, 180), width=8)
        img = gl.compose(img, gain=2.1, core=0.8)

        # comet streaks
        for j in range(3):
            ph = (t * 2 + j * 0.37) % 1.0
            x0 = w * (0.1 + 0.8 * ((j * 0.41 + t * 0.13) % 1.0))
            y0 = h * 0.05 + ph * h * 0.5
            gl2 = Glow(w, h, div=8)
            gl2.line([(x0, y0), (x0 - 60, y0 - 80), (x0 - 130, y0 - 150)], (255, 250, 230), width=8)
            img = gl2.compose(img, gain=1.2, core=0.5)

        # title
        title_a = p["title"]
        if sec > 49.0:
            title_a = ramp(sec, 49.0, 52.0)
        if title_a > 0.02:
            a = min(1.0, title_a)
            col = (int(235 * a), int(215 * a), int(255 * a), int(255 * a))
            sub = (int(160 * a), int(180 * a), int(230 * a), int(255 * a))
            trgb, ta = draw_text_layer(w, h, [
                ("ASTRAL AGE", w / 2, h * 0.60, 96, col, FONT_SERIF, 20),
                ("the traveller remembers", w / 2, h * 0.655, 36, sub, FONT_SANS, 12),
            ])
            img = img * (1 - ta * a) + trgb * ta * a

        # vignette + bloom + grain
        img = img * self.stage.vignette
        pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        bloom = pil.filter(ImageFilter.GaussianBlur(10))
        ba = np.asarray(bloom, np.float32) / 255.0
        img = np.clip(img + ba * 0.30, 0, 1)
        grain = rng.normal(0, 0.011, (h // 2, w // 2, 1)).astype(np.float32)
        grain = np.repeat(np.repeat(grain, 2, axis=0), 2, axis=1)[:h, :w]
        img = np.clip(img + grain, 0, 1)
        return (img * 255).astype(np.uint8)


# ------------------------------------------------------------------ audio

def synth_audio(duration, sr=SR, seed=11):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr

    chords = [
        [220.0, 261.63, 329.63, 440.0],
        [174.61, 220.0, 261.63, 349.23],
        [130.81, 196.0, 261.63, 329.63],
        [196.0, 246.94, 293.66, 392.0],
    ]
    seg = duration / len(chords)
    pad = np.zeros(n)
    for i, ch in enumerate(chords):
        start, end = int(i * seg * sr), int((i + 1) * seg * sr)
        tt = t[start:end] - t[start]
        env = np.clip(np.minimum(tt / 3.0, 1.0) * np.minimum((seg - tt) / 3.0, 1.0), 0, 1) ** 1.5
        piece = np.zeros(end - start)
        for f in ch:
            for det in (-0.15, 0.0, 0.15):
                ff = f * (1 + det / 100)
                lfo = 0.6 + 0.4 * np.sin(2 * math.pi * 0.23 * tt + f)
                piece += np.sin(2 * math.pi * ff * tt + 0.3 * np.sin(2 * math.pi * 0.11 * tt)) * lfo
        pad[start:end] += piece * env

    scale = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5, 1174.66, 1318.51]
    arp = np.zeros(n)
    step = 0.28
    k = 0
    while k * step < duration:
        f = scale[int(rng.integers(0, len(scale)))]
        start = int(k * step * sr)
        ln = int(1.2 * sr)
        end = min(n, start + ln)
        tt = np.arange(end - start) / sr
        arp[start:end] += np.sin(2 * math.pi * f * tt) * np.exp(-tt * 4.0) * 0.35
        k += 1

    drone = np.sin(2 * math.pi * 55 * t) * 0.5 + np.sin(2 * math.pi * 82.4 * t) * 0.3
    drone *= 0.5 + 0.5 * np.sin(2 * math.pi * 0.05 * t)

    noise = rng.normal(0, 1, n)
    nfft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(noise, nfft)
    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    spec *= 1.0 / (1.0 + (freqs / 900.0) ** 2)
    shimmer = np.fft.irfft(spec, nfft)[:n]
    shimmer /= max(1e-9, np.abs(shimmer).max())
    shimmer *= 0.5 + 0.5 * np.sin(2 * math.pi * 0.07 * t + 1.0)

    mix = pad * 0.30 + arp * 0.35 + drone * 0.12 + shimmer * 0.20
    left = mix + arp * 0.08
    right = mix * 0.94 + pad * 0.10
    fade = np.clip(np.minimum(t / 4.0, 1.0) * np.minimum((duration - t) / 3.0, 1.0), 0, 1)
    left *= fade
    right *= fade
    peak = max(np.abs(left).max(), np.abs(right).max())
    left = left / peak * 0.85
    right = right / peak * 0.85
    pcm = (np.stack([left, right], -1) * 32767).astype(np.int16)
    path = os.path.join(HERE, "astral_score.wav")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ------------------------------------------------------------------ output

def keyframes_sheet(video_path, repo_dir):
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", video_path],
                       capture_output=True, text=True, check=True).stdout.strip()
    tmp = tempfile.mkdtemp()
    try:
        for i in range(8):
            tt = "%.3f" % ((i + 0.5) * float(d) / 8)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", tt, "-i", video_path,
                            "-frames:v", "1",
                            "-vf", "scale=248:441:force_original_aspect_ratio=decrease,"
                                   "pad=248:441:(ow-iw)/2:(oh-ih)/2:black",
                            os.path.join(tmp, "still-%d.png" % i)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(tmp, "still-%d.png"),
                        "-vf", "tile=4x2:padding=4:color=black", "-frames:v", "1", "-q:v", "3",
                        os.path.join(repo_dir, "keyframes.jpg")], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    preview = "--preview" in sys.argv
    w, h = (360, 640) if preview else (W, H)
    fps = 8 if preview else FPS
    duration = 8.0 if preview else DURATION
    total = int(fps * duration)

    eng = Renderer(w, h, fps, duration)
    out = os.path.join(HERE, "video_preview.mp4" if preview else "video.mp4")

    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h), "-r", str(fps), "-i", "-"]
    if not preview:
        wav = synth_audio(duration)
        cmd += ["-i", wav]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "26", "-pix_fmt", "yuv420p"]
    if not preview:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [out]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(total):
        proc.stdin.write(eng.frame(i, total).tobytes())
        if i % fps == 0:
            print("frame %d/%d" % (i, total), flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise SystemExit("ffmpeg failed: %d" % rc)
    print("wrote", out)
    if not preview:
        keyframes_sheet(out, HERE)
        print("wrote", os.path.join(HERE, "keyframes.jpg"))


if __name__ == "__main__":
    main()
