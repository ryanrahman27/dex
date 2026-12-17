"""Render an instrument replay from logged poses. No interpolated actions or poses."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import torch
from optics import Studio
from PIL import Image, ImageDraw, ImageFont

INK = "#11191b"
PALE = "#f5f2e8"
MUTE = "#9aaab0"
GOLD = "#ffc268"
MINT = "#99e4ce"


def typeface(size, mono=False):
    path = "DejaVuSansMono" if mono else "DejaVuSans"
    return ImageFont.truetype(path + ".ttf", size)


def panel(shot, eye, t, poses, result, clip):
    pic = Image.new("RGB", (1152, 648), INK)
    pic.paste(Image.fromarray(shot), (0, 0))
    pic.paste(Image.fromarray(eye).resize((192, 192), Image.Resampling.NEAREST), (920, 153))
    pen = ImageDraw.Draw(pic)

    def text(x, y, label, size=16, color=PALE, mono=False):
        pen.text((x, y), label, fill=color, font=typeface(size, mono), anchor="lt")

    text(688, 36, "TAKU    /    CONTACT LAB", 15, MINT, True)
    text(1048, 36, f"0{clip} / 02", 14, MUTE, True)
    text(685, 73, "Dial control", 42)
    text(688, 156, "TARGET", 15, MUTE, True)
    goal = math.degrees(poses[t, 5])
    est = math.degrees(poses[t, 6])
    text(685, 184, f"{goal:+.1f}°", 43, GOLD)
    text(688, 263, "RGB ESTIMATE", 15, MUTE, True)
    text(685, 291, f"{est:+.1f}°", 43)
    text(920, 358, "POLICY CAMERA  96×96", 14, MUTE, True)
    text(688, 408, "DIAL ANGLE", 14, MUTE, True)
    text(970, 408, "30 HZ   /   0.4×", 14, MUTE, True)

    def line(values, col, width):
        if len(values) > 1:
            pen.line(
                [(688 + 424 * i / 41, 495 - float(v) * 0.66) for i, v in enumerate(values)],
                fill=col,
                width=width,
            )

    for y in (435, 495, 555):
        pen.line((688, y, 1112, y), fill="#2a373a")
    line([goal] * 42, GOLD, 2)
    line(poses[: t + 1, 6].rad2deg(), PALE, 3)
    pen.ellipse(
        (684 + t * 424 / 41, 491 - est * 0.66, 692 + t * 424 / 41, 499 - est * 0.66), fill=PALE
    )
    text(688, 596, "ISAAC LAB   /   PPO + CNN", 14, MUTE, True)
    if t == 41:
        text(958, 596, f"FINAL {math.degrees(result[2]):+.1f}°", 15, MINT, True)
    else:
        text(976, 596, f"FRAME {t + 1:02d} / 42", 14, MUTE, True)
    return pic


def movie(dirs, out):
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1152x648",
            "-framerate",
            "12",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for clip, root in enumerate(dirs, 1):
            cfg = json.loads((root / "results.json").read_text())
            trace = torch.load(root / "trace.pt", weights_only=True, map_location="cpu")[0]
            # Show the longest requested turns in each direction, irrespective of outcome.
            turns = trace[0, :, 5] - trace[0, :, 3]
            idx = int(turns.argmin() if clip == 1 else turns.argmax())
            result = torch.load(root / "trials.pt", weights_only=True, map_location="cpu")[idx]
            poses = trace[:, idx]
            cam = Studio(cfg["radius"], 96, warm=cfg["warm"])
            angled = Studio(cfg["radius"], 648, hero=True, warm=cfg["warm"])
            print("SHOW", root, idx, flush=True)
            for t, row in enumerate(poses.numpy()):
                pose = row[3], row[0], row[2]
                eye = cam.frame(*pose, spp=cfg["spp"], seed=t * trace.shape[1] + idx)
                shot = angled.frame(*pose, spp=96, seed=t)
                pic = panel(shot, eye, t, poses, result, clip)
                if t == 10:
                    pic.save(out.with_name(f"frame-{clip}.jpg"), quality=94)
                process.stdin.write(pic.tobytes())
                if t % 10 == 0:
                    print("FRAME", clip, t, flush=True)
            for _ in range(12):
                process.stdin.write(pic.tobytes())
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError("video encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs=2)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    movie(a.runs, a.out)
