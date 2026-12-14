"""Make slowed, clearly labeled versions of the two 4-way demo videos for slide 9.

Adds a large method label to each quadrant, a LOST / TRACKING badge in the
S07 worker video, a scene tag in the cargo video, and slows playback.
Outputs: docs/videos/*_slide.mp4 (originals are left untouched).
"""
import subprocess
import tempfile
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "docs" / "videos"
POSTER = ROOT / "docs" / "figures"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
LABELS = ["RAW FOG", "CLAHE", "DCP", "DCP → CLAHE"]
ORIGIN = [(0, 0), (640, 0), (0, 360), (640, 360)]
BLUE, RED, GREEN = (30, 64, 175), (200, 30, 30), (22, 140, 60)


def font(sz):
    return ImageFont.truetype(FONT, sz)


def badge(d, x, y, txt, fill, sz=30, anchor="ld"):
    f = font(sz)
    l, t, r, b = d.textbbox((x, y), txt, font=f, anchor=anchor)
    d.rounded_rectangle((l - 12, t - 8, r + 12, b + 8), radius=8, fill=fill)
    d.text((x, y), txt, font=f, fill=(255, 255, 255), anchor=anchor)


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
    return out


def labels(d):
    for i, (ox, oy) in enumerate(ORIGIN):
        badge(d, ox + 16, oy + 345, LABELS[i], BLUE if i == 3 else (17, 24, 39), sz=30)


def encode(frames, fps, out):
    with tempfile.TemporaryDirectory() as td:
        for k, im in enumerate(frames):
            im.save(f"{td}/{k:05d}.png")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", f"{td}/%05d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                        str(out)], check=True)
    print("wrote", out, f"{len(frames) / fps:.1f}s")


def s07():
    src = read_frames(VID / "demo_s07_person_tracking_4way.mp4")
    out = []
    # worker visible n=0..22; raw loses track from n=18, CLAHE from n=21; DCP & combo keep it to n=22
    for n in range(23):
        im = src[n].copy()
        d = ImageDraw.Draw(im)
        labels(d)
        if n >= 18:
            badge(d, 624, 345, "LOST", RED, sz=30, anchor="rd")
            badge(d, 1264, 345, "LOST" if n >= 21 else "TRACKING", RED if n >= 21 else GREEN, sz=30, anchor="rd")
            badge(d, 624, 705, "TRACKING", GREEN, sz=30, anchor="rd")
            badge(d, 1264, 705, "TRACKING", GREEN, sz=30, anchor="rd")
        out.append(im)
    out += [out[-1]] * 9  # hold the key frame ~3 s at 3 fps
    encode(out, 3, VID / "demo_s07_person_tracking_4way_slide.mp4")
    out[-1].convert("RGB").save(POSTER / "video_poster_s07_slide.jpg", quality=92)


def cargo():
    src = read_frames(VID / "demo_warehouse_meat_icebox_4way.mp4")
    out = []
    for n, fr in enumerate(src):
        im = fr.copy()
        d = ImageDraw.Draw(im)
        labels(d)
        tag = "S03 · MEAT" if n < 50 else "S06 · WHITE ICEBOX"
        badge(d, 624, 345, tag, (17, 24, 39), sz=26, anchor="rd")
        out.append(im)
    encode(out, 6, VID / "demo_warehouse_meat_icebox_4way_slide.mp4")
    out[72].convert("RGB").save(POSTER / "video_poster_warehouse_slide.jpg", quality=92)


if __name__ == "__main__":
    s07()
    cargo()
