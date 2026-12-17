"""Title, measured telemetry, original synthesized soundtrack and H.264 master."""

import argparse
import json
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from taku_live.console_score import grade, load_take

FPS = 24
RATE = 48000
TITLE = {
    "patch": "Seat the plug",
    "level": "Set the level",
    "dial": "Tune the dial",
    "key": "Press record",
}


def sound(dest, frames):
    """A quiet original synth bed. Transients are timed to the measured run."""
    n = len(frames) * RATE // FPS
    rng = np.random.default_rng(7845)
    mix = np.zeros((n, 2))

    def note(start, duration, freq, vol, pan=0.0, attack=0.003, noise=0.0, decay=4.0, bend=0.0):
        i = round(start * RATE)
        t = np.arange(min(n - i, int(duration * RATE))) / RATE
        if not len(t):
            return
        env = np.minimum(1, t / attack) * np.exp(-decay * t / duration)
        phase = 2 * np.pi * (t * freq + bend * (1 - np.exp(-30 * t)))
        x = np.sin(phase) + 0.15 * np.sin(phase * 2.001) + 0.06 * np.sin(phase * 3.003)
        if noise:
            x += rng.standard_normal(len(x)) * noise
        mix[i : i + len(t)] += np.outer(vol * x * env, [1 - pan, 1 + pan])

    for i, s in enumerate(np.arange(0, n / RATE, 0.28)):
        chord = [
            [146.83, 220, 277.18, 329.63],
            [123.47, 185, 277.18, 293.66],
            [98, 146.83, 220, 246.94],
            [110, 164.81, 220, 329.63],
        ][(i // 16) % 4]
        if i % 16 == 0:
            for j, f in enumerate(chord):
                note(s, 6.0, f, 0.035, 0.32 * (-1) ** j, attack=0.58, decay=2.6)
        if i % 4 == 0:
            note(s, 0.65, chord[0] * 0.5, 0.11, attack=0.012, decay=2.6, bend=0.4)
        if i % 8 in (0, 2, 3, 6):
            f = chord[[2, 0, 1, 3, 2, 3, 1, 2][i % 8]] * 2
            note(s, 1.3, f, 0.045, pan=0.25 * (-1) ** i, attack=0.009)
            note(s + 0.42, 1.25, f, 0.014, pan=-0.45, attack=0.02)
    seen = None
    for i, f in enumerate(frames):
        s = i / FPS
        if f["skill"] == seen:
            continue
        seen = f["skill"]
        if seen in ("grasp", "release", "press", "lift"):
            note(s + 0.09, 0.085, 320 if seen == "press" else 555, 0.078, noise=0.85, bend=2.2)
            note(s + 0.105, 0.15, 156, 0.075, noise=0.2)
        if seen == "retract":
            note(s, 0.85, 880, 0.034, 0.22, attack=0.009)
    for i in range(2):
        mix[:, i] = np.convolve(mix[:, i], [0.15, 0.7, 0.15], mode="same")
    t = np.arange(n) / RATE
    mix *= np.clip(np.minimum(t / 0.28, (t[-1] - t) / 1.25), 0, 1)[:, None]
    with wave.open(str(dest), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes((np.tanh(1.5 * mix) * 32767).astype("<i2").tobytes())


def value(frame, episode):
    task = frame["task"]
    reading = frame["score"][task]
    if task == "dial":
        return f"{np.degrees(reading):+.1f}°  /  {episode['angle']:+g}°"
    if task == "patch":
        return f"{max(0, 24 + reading * 1000):04.1f}  /  48 mm"
    if task == "level":
        return f"{(reading / 0.066 + 0.5) * 100:04.1f}  /  {episode['level']:g}%"
    return f"{abs(reading * 1000):.1f} mm"


@lru_cache
def font(size, face):
    base = Path("/usr/share/fonts/truetype")
    name = {
        "display": "ubuntu/Ubuntu-M.ttf",
        "light": "ubuntu/Ubuntu-L.ttf",
        "mono": "dejavu/DejaVuSansMono.ttf",
    }[face]
    path = base / name
    if not path.is_file():
        path = base / "dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(str(path), size)


def titles(im, i, frame, episode, total):
    w, h = im.size
    scale = w / 1920

    def u(x):
        return int(x * scale)

    # Graduated edge shadows preserve the full, uncropped camera frame.
    v = np.arange(h) / h
    opacity = (
        0.50 * np.clip((v - 0.696) / 0.304, 0, 1) ** 1.45
        + 0.35 * np.clip(1 - v / 0.20, 0, 1) ** 1.8
    )
    mask = Image.fromarray((opacity * 255).astype(np.uint8)[:, None]).resize((w, h))
    im.paste((6, 10, 13), (0, 0, w, h), mask)
    d = ImageDraw.Draw(im)
    white = (251, 247, 235)
    amber = (255, 160, 85)

    def label(at, s, size, face="mono", color=white, anchor="ls"):
        d.text(tuple(map(u, at)), s, font=font(u(size), face), anchor=anchor, fill=color)

    def rect(bounds, col):
        d.rectangle(tuple(map(u, bounds)), col)

    task = frame["task"]
    idx = episode["tasks"].index(task)
    rect((72, 61, 82, 85), amber)
    rect((88, 54, 98, 85), amber)
    rect((104, 66, 114, 85), amber)
    label((135, 84), "TAKU", 32, "display")
    label((1848, 83), "ISAAC SIM 6    /    RTX", 22, anchor="rs")
    if i < 40:
        label((70, 884), "01   /   MANIPULATION STUDIES", 23, color=amber)
        label((65, 992), "Signal chain", 92, "display")
    elif i >= total - 45:
        label((70, 887), "ONE CONTINUOUS RUN", 23, color=amber)
        label((67, 985), "Take complete", 75, "display")
    else:
        label((72, 902), f"{idx + 1:02d}    /    {frame['skill'].upper()}", 25, color=amber)
        label((68, 986), TITLE[task], 64, "display")
        label((1848, 980), value(frame, episode), 40, anchor="rs")
        label((1848, 920), "MEASURED", 20, anchor="rs")
    rect((72, 1020, 1848, 1022), (128, 130, 127))
    rect((72, 1020, 72 + 1776 * i / (total - 1), 1023), amber)
    return im


def edit(source, folder, out):
    episode = load_take(source)
    if not grade(episode)["passed"]:
        raise ValueError("Episode failed")
    shots = json.loads((folder / "shots.json").read_text())
    frames = [episode["frames"][idx] for _, _, idx in shots]
    wav = folder / "track.wav"
    sound(wav, frames)
    size = Image.open(folder / "0000.jpg").size
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{size[0]}x{size[1]}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(wav),
        "-c:v",
        "libx264",
        "-threads",
        "8",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for i, f in enumerate(frames):
            with Image.open(folder / f"{i:04d}.jpg") as im:
                titles(im, i, f, episode, len(frames))
                enc.stdin.write(im.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    print("MASTER", out, len(frames), size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("runs/isaac"))
    parser.add_argument("--frames", type=Path, default=Path("runs/film"))
    parser.add_argument("--out", type=Path, default=Path("runs/taku-isaac.mp4"))
    args = parser.parse_args()
    edit(args.input, args.frames, args.out)
