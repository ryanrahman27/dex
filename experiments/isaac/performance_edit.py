"""Clock-accurate video master with two deck positions and wrist feedback."""

import argparse
import json
import subprocess
import wave
from io import BytesIO
from pathlib import Path

import numpy as np
from edit import font, observation
from performance_film import INTRO, OUTRO
from performance_sound import decode, grid, mix
from PIL import Image, ImageDraw

from taku_live.console_mix import HZ, TICK, assess, edit_timeline
from taku_live.console_performance import kind
from taku_live.console_score import load_take

WHITE = "#faf6ea"
TEAL = "#77e9d2"
AMBER = "#ffad67"
DIM = "#b8cacf"
DARK = "#0b151a"


def name(move):
    part = move["control"]
    k = kind(part)
    v = move["value"]
    if k == "cross":
        return f"Crossfade to {v:g}% B"
    if k == "filter":
        return f"Filter {part[-1]}   {v:+g}\u00b0"
    if k == "pitch":
        return f"Pitch {part[-1]}   {v:+g}%"
    if k == "jog":
        return f"Scratch {part[-1]}   \u00d7 {v:g}"
    if k == "wait":
        return f"Hold for {v:g} beats"
    return ("Beat sync" if k == "sync" else k.title()) + " " + part[-1]


def overlay(im, ep, frame, row, idx, n, source, peaks):
    w, h = im.size

    def u(x):
        return round(x * w / 1920)

    def rect(x, y, right, bottom, color):
        d.rectangle((u(x), u(y), u(right), u(bottom)), color)

    def label(x, y, text, sz=22, color=WHITE, face="mono", anchor="ls"):
        d.text((u(x), u(y)), text, fill=color, font=font(u(sz), face), anchor=anchor)

    v = np.arange(h) / h
    alpha = np.maximum(
        0.75 * np.clip((v - 0.57) / 0.26, 0, 1) ** 2, 0.55 * np.clip(1 - v / 0.2, 0, 1) ** 1.5
    )
    im.paste(
        (3, 9, 14),
        (0, 0, w, h),
        Image.fromarray((alpha * 255).astype(np.uint8)[:, None]).resize(im.size),
    )
    d = ImageDraw.Draw(im)
    for j, top in enumerate((53, 42, 60)):
        rect(60 + 15 * j, top, 69 + 15 * j, 78, AMBER)
    label(118, 78, "TAKU", 33, WHITE, "display")
    label(1858, 76, "ISAAC SIM 6     /     PHYSX", 21, WHITE, "mono", "rs")
    doc = ep["performance"]
    planner = "ASTRA 6.3" if doc["model"] == "gpt-6.3-astra" else "LOCAL SCORE"
    if idx < INTRO:
        label(60, 702, planner + "   +   LOW-LEVEL RGB SKILLS", 24, TEAL)
        label(55, 797, "Two decks, one arm", 86, WHITE, "display")
        label(
            61,
            855,
            "Play    /    Beat sync    /    Scratch    /    Transition"
            if doc["moves"] == default_moves()
            else "    /    ".join(name(m) for m in doc["moves"][:4])[:80],
            29,
        )
    elif idx >= n - OUTRO:
        label(60, 702, planner + "    /    MEASURED PERFORMANCE", 23, TEAL)
        label(
            56,
            794,
            f"{len(doc['moves'])} of {len(doc['moves'])} moves complete",
            74,
            WHITE,
            "display",
        )
        label(60, 851, "30 Hz motor commands    /    480 Hz physics", 26, DIM)
    else:
        seg = frame["segment"]
        label(60, 704, f"{planner}    /    {seg + 1:02} OF {len(doc['moves']):02}", 23, TEAL)
        label(57, 787, name(doc["moves"][seg]), 66, WHITE, "display")
        label(60, 849, "RGB POLICY", 22, AMBER)
        label(258, 852, frame["skill"].upper(), 32)
        obs = frame["rgb"]
        if obs and Path(obs).name == obs:
            rect(1616, 118, 1858, 407, DARK)
            with Image.open(BytesIO(observation(source, obs))) as crop:
                im.paste(crop.resize((u(218), u(218))), (u(1628), u(131)))
            label(1629, 385, "WRIST RGB" if "hand" in obs else "SURVEY RGB", 19, TEAL)
            label(1845, 385, obs[:4], 17, WHITE, "mono", "rs")
        for j in range(72):
            level = peaks[max(0, idx - 71 + j)]
            rect(
                1286 + j * 8,
                812 - level * 38,
                1290 + j * 8,
                813 + level * 38,
                TEAL if j < 48 else AMBER,
            )
    rect(55, 899, 1864, 1039, DARK)
    for side, x, col in [("A", 83, TEAL), ("B", 1242, AMBER)]:
        a = row[side]
        state = (
            "REVERSE"
            if a["end"] < a["start"]
            else "VINYL"
            if a["scratch"]
            else "PLAY"
            if a["playing"]
            else "CUE"
        )
        if a["loop"]:
            state += " LOOP"
        if a["echo"]:
            state += " FX"
        label(x, 954, side, 38, col, "display")
        label(x + 61, 954, f"{a['bpm']:05.1f} BPM", 31)
        label(x + 588, 952, state, 22, col, "mono", "rs")
        phase = a["start"] % 4
        for j in range(4):
            rect(
                x + 148 * j,
                990,
                x + 148 * j + 139,
                998,
                col if j == int(phase) and a["playing"] else "#38494f",
            )
        rect(x + phase * 148, 980, x + phase * 148 + 3, 1007, WHITE)
    label(958, 952, f"{row['cross'] * 100:04.1f}% B", 28, WHITE, "mono", "ms")
    rect(767, 990, 1153, 996, "#48585e")
    handle = 767 + 386 * row["cross"]
    rect(handle - 5, 978, handle + 5, 1008, WHITE)
    return im


def default_moves():
    from taku_live.console_performance import example

    return example()


def edit(source, folder, out, tracks=None, silent=False):
    ep = load_take(source)
    if not assess(ep)["passed"]:
        raise ValueError("Incomplete set")
    shots = json.loads((folder / "shots.json").read_text())
    bpm = ep["performance"]["bpm"]
    rows = edit_timeline(ep["frames"], bpm)
    if len(shots) != len(rows):
        raise ValueError("Video and sensor clocks differ")
    wav = folder / "set.wav"
    if not silent:
        songs = [decode(x) for x in tracks] if tracks else None
        offsets = [grid(x, b)[1] for x, b in zip(songs, bpm)] if songs else [0.0, 0.0]
        mix(wav, rows, bpm, songs, offsets)
        with wave.open(str(wav), "rb") as stream:
            peaks = (
                np.abs(np.frombuffer(stream.readframes(stream.getnframes()), "<i2").astype(float))
                .reshape(len(rows), TICK * 2)
                .max(1)
                / 32767.0
            )
    else:
        peaks = np.zeros(len(rows))
    with Image.open(folder / "0000.jpg") as first:
        w, h = first.size
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(HZ),
        "-i",
        "-",
    ]
    if not silent:
        cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "256k"]
    cmd += [
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-threads",
        "8",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for i, (_, _, idx) in enumerate(shots):
            with Image.open(folder / f"{i:04d}.jpg") as im:
                enc.stdin.write(
                    overlay(
                        im, ep, ep["frames"][idx], rows[i], i, len(rows), source, peaks
                    ).tobytes()
                )
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Encoder error")
    print("MASTER", out, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tracks", nargs=2, type=Path)
    parser.add_argument("--silent", action="store_true")
    args = parser.parse_args()
    edit(args.input, args.frames, args.out, args.tracks, args.silent)
