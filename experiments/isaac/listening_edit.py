"""Render a monitoring film on the audio clock from one recorded streaming session."""

import argparse
import base64
import json
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
from edit import font
from film_motion import display_row, read_rows
from PIL import Image, ImageDraw

from taku_live.console_radio import HZ


def direction(report, row):
    """Display only information available by the current audio tick."""
    turn = report["decisions"][row["calls"] - 1]
    prefix = f"ASTRA 6.3    /    {row['calls']:02d}"
    if row["thinking"]:
        if report.get("by_ear"):
            return prefix + "    /    LISTENING BY EAR"
        return prefix + "    /    REVIEWING AUDIO + RGB"
    if "error" in turn:
        return prefix + "    /    REQUEST FAILED"
    action = turn["action"]
    key = action["control"]
    value = f" {action['value']:g}%" if key == "cross" else ""
    if key.startswith(("pitch", "jog", "filter")):
        value = f" {action['value']:g}"
    status = f"PROPOSED {key.upper()}{value}"
    if key == "listen":
        status = "KEEP LISTENING"
    elif key == "end":
        status = "END SET"
    elif "edit_segment" in turn:
        applied = turn.get("applied", float("inf")) < row["meters"]["t"]
        status = ("UPDATED " if applied else "REQUESTED ") + key.upper() + value
    elif turn.get("accepted", float("inf")) < row["meters"]["t"]:
        status = f"CALLED {key.upper()}{value}"
    if report.get("by_ear"):
        cue = " + B CUE" if turn.get("cue_seconds") else ""
        return f"{prefix}    /    {turn['seconds']:g} s AUDIO{cue}    /    {status}"
    views = len(turn["images"])
    unit = "VIEW" if views == 1 else "VIEWS"
    return f"{prefix}    /    {turn['seconds']:g} s AUDIO + {views} {unit}    /    {status}"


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
    dual = "jog" in tick
    follower = tick.get("follower", "B")
    local = (
        report.get("local_music", False)
        or "cue_seconds" in report
        and not report.get("demo_tracks")
    )
    if local and actor == "MANUAL":
        actor = "LOCAL AUDIO"
    if ts < 4:
        label(50, 558, actor + "   +   LEARNED ROBOT SKILLS", 21, teal)
        title = "Two hands on the mix" if dual else "Mix by ear"
        label(45, 637, "By ear" if report.get("by_ear") else title, 78, white, "display")
        label(
            50,
            690,
            "Live audio   /   Astra selects each gesture"
            if report.get("by_ear")
            else "Pitch fader   /   Jog wheel   /   Crossfader"
            if dual
            else "Two records   /   Physical pitch control   /   No Sync button",
            23,
        )
    elif ts > report["final"]["t"] - 4 and local:
        label(50, 555, "PRIVATE SESSION     /     " + actor, 21, teal)
        label(
            48,
            626,
            "On the second record" if tick["mix"] > 50 else "On the first record",
            55,
            white,
            "display",
        )
        caption = "Two local tracks   /   Original performance audio"
        if report.get("continuous"):
            caption = f"{row['calls']} model calls   /   {len(report['completed'])} physical gestures   /   Original performance audio"
        label(50, 675, caption, 20)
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
            side = key[-1]
            previous = report["completed"][: row["completed"]]
            looping = sum(m["move"]["control"] == key for m in previous) % 2
            title = {
                "playB": "Start deck B",
                "cueA": "Cue deck A",
                "playA": "Toggle deck A",
                "loopB": "Release the loop" if looping else "Loop four beats on B",
                "loopA": "Release the loop" if looping else "Loop four beats on A",
                "filter" + side: f"Filter {side}   {item['value']:+g}°",
                "echo" + side: f"Toggle echo on {side}",
                "jogA": f"Scratch A   × {item['value']:g}",
                "matchB": "Match B by ear",
                "matchA": "Match A by ear",
                "cross": f"Blend to {item['value']:g}% B",
                "jogB": f"Scratch B   \u00d7 {item['value']:g}",
            }.get(key, key)
        elif row["completed"] >= len(report["completed"]):
            title = "On deck B" if tick["mix"] > 50 else "On deck A"
        call = row["calls"]
        stage = "LISTENING" if row["thinking"] else "CONTROLLING"
        if row["skill"] == "nudge":
            title = "Nudge the jog wheel"
        director = (
            f"{actor}    /    {stage}    /    {call:02d} CALLS"
            if call
            else "MANUAL SEQUENCE    /    LEARNED ROBOT SKILLS"
        )
        if call and report.get("continuous"):
            director = direction(report, row)
        label(50, 550, director, 19, teal)
        label(48, 619, title, 60, white, "display")
        detail = (row.get("arm") or "arm").upper() + "    /    " + row["skill"].upper()
        if row.get("both"):
            detail = (
                "LEFT   JOG B      +      RIGHT   "
                if follower == "B"
                else "RIGHT   JOG A      +      LEFT   "
            ) + row["skill"].upper()
        label(52, 673, detail, 21, amber)
        label(
            1548,
            673,
            f"PITCH {follower}  {tick['pitch']:+.2f}%     JOG {follower}  {tick['jog']:+.1f}°"
            if dual
            else f"PITCH B  {tick['pitch']:+.2f}%     BEND  {tick['bend']:+.2f}%",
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
        state = "PLAY" if tick["playing"][i] else "CUE"
        if tick.get("loop", [False, False])[i]:
            state = "LOOP"
        label(x + 434, 781, state, 18, col, "mono", "rs")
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


def pictures(rows, count, fps):
    if fps is not None:
        # Don't pin a sparse sensor image over a continuous camera shot.
        for i in range(count):
            yield i, display_row(rows, i, fps), None
        return
    wrist = None
    idx = 0
    final_motion = max(i for i, row in enumerate(rows) if row["inputs"])
    for n, row in enumerate(rows):
        idx += len(row["inputs"])
        wrist = row.get("wrist", wrist)
        frame = idx + 90
        if idx == 0:
            frame = min(89, n)
        if idx == count - 271:
            frame = (
                count - 1 - round(179 * (len(rows) - 1 - n) / max(1, len(rows) - 1 - final_motion))
            )
        yield frame, row, wrist


def edit(folder, record, out):
    report = json.loads((record / "report.json").read_text())
    rows = read_rows(record)
    count = len(json.loads((folder / "shots.json").read_text()))
    clock = folder / "clock.json"
    fps = None
    if clock.is_file():
        meta = json.loads(clock.read_text())
        fps = meta["fps"]
        if (
            not isinstance(fps, int)
            or fps < HZ
            or fps % HZ
            or count != meta["frames"]
            or count != len(rows) * (fps // HZ)
        ):
            raise ValueError("Render does not match the audio clock")
    elif count != 270 + 1 + sum(len(r["inputs"]) for r in rows):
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
        str(fps or HZ),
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
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for frame, row, wrist in pictures(rows, count, fps):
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
