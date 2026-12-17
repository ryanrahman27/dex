"""Render a monitoring film on the audio clock from one recorded streaming session."""

import argparse
import base64
import gzip
import json
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
from edit import font
from PIL import Image, ImageDraw

from taku_live.console_radio import HZ


def overlay(im, row, report, wrist):
    w, h = im.size
    scale = w / 1600
    tick = row["meters"]
    ts = tick["t"]
    alpha = np.arange(h) / h
    shade = (
        np.maximum(
            0.56 * np.clip(1 - alpha / 0.24, 0, 1), 0.92 * np.clip((alpha - 0.5) / 0.33, 0, 1)
        )
        ** 1.25
        * 255
    ).astype("uint8")
    im.paste((4, 14, 17), (0, 0, w, h), Image.fromarray(shade[:, None]).resize(im.size))
    d = ImageDraw.Draw(im)
    teal, amber, white, dim, dark = "#76ebd4", "#ffb375", "#fff9ef", "#b3c6c9", "#09181c"

    def u(v):
        return round(v * scale)

    def rect(x, y, r, b, col):
        d.rectangle((u(x), u(y), u(r), u(b)), col)

    def label(x, y, text, size=20, col=white, style="mono", anchor="ls"):
        d.text((u(x), u(y)), text, font=font(u(size), style), fill=col, anchor=anchor)

    for i, v in enumerate([13, 25, 19]):
        rect(48 + 12 * i, 63 - v, 55 + 12 * i, 63, amber)
    label(97, 63, "TAKU", 29, white, "display")
    label(1548, 60, f"ISAAC SIM 6     /     {ts:05.2f} s", 19, white, "mono", "rs")
    actor = "ASTRA 6.3" if report["source"] == "astra" else "MANUAL"
    if ts < 4:
        label(50, 558, actor + "   +   LEARNED ROBOT SKILLS", 21, teal)
        label(45, 637, "Mix by ear", 78, white, "display")
        label(50, 690, "Two records   /   Physical pitch control   /   No Sync button", 23)
    elif ts > report["final"]["t"] - 4:
        label(50, 525, "MUSIC   /   KEVIN MACLEOD   /   INCOMPETECH.COM", 21, teal)
        label(48, 592, "Enter the Party   +   EDM Detection Mode", 51, white, "display")
        label(50, 643, "CC BY 4.0   /   Excerpts mixed, repitched and scratched", 22)
        label(50, 684, "https://creativecommons.org/licenses/by/4.0/", 18, dim)
    else:
        item = row["active"]
        title = "Listening for the beat"
        if item:
            key = item["control"]
            title = {
                "playB": "Start deck B",
                "matchB": "Match B by ear",
                "cross": f"Blend to {item['value']:g}% B",
                "jogB": f"Scratch B   \u00d7 {item['value']:g}",
            }.get(key, key)
        elif row["completed"] >= len(report["completed"]):
            title = "On deck B"
        call = row["calls"]
        stage = "LISTENING" if row["thinking"] else "CONTROLLING"
        label(50, 550, f"{actor}    /    {stage}    /    {call:02d} CALLS", 19, teal)
        label(48, 619, title, 60, white, "display")
        label(52, 673, "ARM    " + row["skill"].upper(), 21, amber)
        label(
            1548,
            673,
            f"PITCH B  {tick['pitch']:+.2f}%     BEND  {tick['bend']:+.2f}%",
            19,
            white,
            "mono",
            "rs",
        )
        if wrist:
            rect(1335, 96, 1548, 353, dark)
            with Image.open(BytesIO(base64.b64decode(wrist))) as f:
                im.paste(f.resize((u(193), u(193))), (u(1345), u(106)))
            label(1347, 333, "WRIST RGB", 17, teal)
    rect(44, 728, 1556, 856, dark)
    for i, (tag, x, col) in enumerate([("A", 74, teal), ("B", 1091, amber)]):
        label(x, 784, tag, 34, col, "display")
        label(x + 48, 782, f"{tick['bpm'][i]:.2f} BPM", 29)
        label(x + 434, 781, "PLAY" if tick["playing"][i] else "CUE", 18, col, "mono", "rs")
        level = 1 - tick["mix"] / 100 if i == 0 else tick["mix"] / 100
        rect(x, 811, x + 434, 819, "#314549")
        if level > 0:
            rect(x, 811, x + 434 * level, 819, col)
    label(800, 779, f"{tick['mix']:.1f}% B", 25, white, "mono", "ms")
    phase = abs(tick["phase"]) * 60000 / tick["bpm"][0]
    caption = (
        f"EST. OFFSET  {phase:.1f} ms" if tick["heard"] and all(tick["playing"]) else "CUE MONITOR"
    )
    label(800, 820, caption, 17, dim, "mono", "ms")
    return im


def edit(folder, record, out):
    report = json.loads((record / "report.json").read_text())
    with gzip.open(record / "timeline.jsonl.gz", "rt") as f:
        rows = [json.loads(x) for x in f]
    shots = json.loads((folder / "shots.json").read_text())
    if len(shots) != 270 + 1 + sum(len(r["inputs"]) for r in rows):
        raise ValueError("Mismatched telemetry and pose counts")
    with Image.open(folder / "0000.jpg") as first:
        w, h = first.size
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
        f"{w}x{h}",
        "-r",
        str(HZ),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "8",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    wrist = None
    idx = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for n, row in enumerate(rows):
            idx += len(row["inputs"])
            wrist = row.get("wrist", wrist)
            frame = idx + 90
            if idx == 0:
                frame = min(89, n)
            if idx == len(shots) - 271:
                frame = len(shots) - 1 - min(179, 2 * (len(rows) - 1 - n))
            with Image.open(folder / f"{frame:04d}.jpg") as im:
                p.stdin.write(overlay(im, row, report, wrist).tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Video export failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--record", type=Path, default=Path("benchmarks/listening"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    edit(args.frames, args.record, args.out)
