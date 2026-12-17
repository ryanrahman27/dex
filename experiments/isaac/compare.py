"""Two measured timelines, including failed controls. No synthetic motor interpolation."""

import argparse
import hashlib
import itertools
import json
import math
import subprocess
from bisect import bisect_right
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from taku_live.console_score import grade, load_take

FPS = 24
SPEED = 3
WHITE = "#f7f6ef"
DIM = "#abbabf"
ICE = "#83e8d6"
GOLD = "#ffac64"


def timings(ep, delay):
    run = ep["execution_seconds"]
    stamps = [f["elapsed"] for f in ep["frames"]]
    if (
        stamps[0] != 0
        or any(a >= b for a, b in itertools.pairwise(stamps))
        or not all(math.isfinite(x) for x in [delay, run, *stamps])
        or stamps[-1] > run
        or delay <= 0
    ):
        raise ValueError("Invalid timestamps")
    score = grade(ep)
    return {
        "response_seconds": delay,
        "control_seconds": run,
        "combined_seconds": run + delay,
        "simulated_seconds": (len(stamps) - 1) / 30,
        "passed": score["passed"],
        "checks": score["checks"],
    }


def compare(a, b, evidence):
    for field in ("seed", "style", "initial", "angle", "level", "tasks", "rgb", "booth"):
        if a[field] != b[field]:
            raise ValueError("Scene or goal mismatch")
    if a["frames"][0]["q"] != b["frames"][0]["q"]:
        raise ValueError("Arm reset mismatch")
    p, d = a["planner"], b["direct"]
    if a.get("direct") or b["planner"] or not d or not p or d["status"] != "completed":
        raise ValueError("Expected a plan and a direct program")
    if any(p[key] != d[key] for key in ("model", "instruction", "image_sha256")):
        raise ValueError("Request mismatch")
    if p["image_sha256"] != hashlib.sha256((evidence / "plan.jpg").read_bytes()).hexdigest():
        raise ValueError("Photo mismatch")
    for name, body in [("planner", p), ("direct", d)]:
        if body != json.loads((evidence / (name + ".json")).read_text()):
            raise ValueError("Receipt mismatch")
    plan = json.loads((evidence / "plan-time.json").read_text())
    return {
        "model": p["model"],
        "seed": a["seed"],
        "style": a["style"],
        "instruction": p["instruction"],
        "timing": "One API response plus one initialized control loop per path. Excludes setup, transfer and film.",
        "policies": timings(a, plan["seconds"]),
        "servo": timings(b, d["seconds"]),
    }


def schedule(ep, stats, clock):
    stamps = [f["elapsed"] for f in ep["frames"]]
    return [max(0, bisect_right(stamps, t - stats["response_seconds"]) - 1) for t in clock]


def draw(folder, episodes, report, indices, now, end):
    from edit import font

    im = Image.new("RGB", (1920, 1080), "#0b1419")
    d = ImageDraw.Draw(im)

    def label(x, y, s, size, col=WHITE, face="mono", anchor="ls"):
        d.text((x, y), s, font=font(size, face), fill=col, anchor=anchor)

    label(42, 61, "TAKU    /    ISAAC SIM 6     +     ASTRA 6.3", 24, ICE)
    plan = episodes[0]
    names = {
        "patch": "Patch",
        "level": f"Level {plan['level']:g}%",
        "dial": f"Filter {plan['angle']:+g}\u00b0",
        "key": "Record",
    }
    label(40, 132, "    /    ".join(names[k] for k in plan["tasks"]), 49, WHITE, "display")
    label(1876, 57, f"{SPEED}x PLAYBACK    /    SHARED CLOCK", 21, DIM, anchor="rs")
    label(1876, 132, f"{now:05.2f} s", 51, WHITE, anchor="rs")
    for i, (ep, idx, name, col, title) in enumerate(
        zip(
            episodes,
            indices,
            ("policies", "servo"),
            (ICE, GOLD),
            ("Astra + RGB skills", "Astra + generated code"),
        )
    ):
        x = 44 + 930 * i
        info = report[name]
        d.rectangle((x, 173, x + 899, 175), col)
        label(x, 235, title, 42, WHITE, "display")
        label(x + 900, 232, "PLAN" if not i else "WAYPOINTS", 21, col, anchor="rs")
        frame = ep["frames"][idx]
        with Image.open(folder / ("view-" + name) / f"{idx:04d}.jpg") as jpg:
            im.paste(jpg.resize((900, 506)), (x, 266))
        delay = info["response_seconds"]
        done = now >= info["combined_seconds"]
        if now < delay:
            phase = "Planning skills" if not i else "Writing motion program"
            status = "ASTRA 6.3"
        elif done:
            phase = "Complete" if info["passed"] else "Incomplete"
            status = f"{sum(info['checks'].values())} / {len(ep['tasks'])} PASSED"
        else:
            phase = frame["task"].capitalize() + "   /   " + frame["skill"]
            status = "CONTROLLING"
        if "dial" in ep["tasks"]:
            angle = math.degrees(frame["score"]["dial"])
            d.rectangle((x + 15, 706, x + 373, 757), "#0b1419")
            label(x + 31, 742, f"DIAL  {angle:+6.1f}\u00b0  /  {ep['angle']:+g}\u00b0", 25, col)
        label(x, 833, phase, 38, col, "display")
        label(x + 900, 830, status, 24, col, anchor="rs")
        for j, (caption, elapsed) in enumerate(
            [
                ("ASTRA", min(now, delay)),
                ("ARM LOOP", max(0, min(now - delay, info["control_seconds"]))),
                ("COMBINED", min(now, info["combined_seconds"])),
            ]
        ):
            left = x + j * 306
            label(left, 892, caption, 21, DIM)
            label(left, 945, f"{elapsed:05.2f} s", 35)
        d.rectangle((x, 972, x + 899, 977), "#273940")
        d.rectangle((x, 972, x + round(899 * min(now, info["combined_seconds"]) / end), 977), col)
    label(
        44,
        1040,
        "Same request and photo    /    One run per side    /    Setup and rendering excluded",
        23,
        DIM,
    )
    label(1874, 1040, "AUDIO   /   LEFT", 21, ICE, anchor="rs")
    return im


def film(source, episodes, report, out):
    from music import mix

    end = max(report[k]["combined_seconds"] for k in ("policies", "servo"))
    clock = np.minimum(np.arange(math.ceil(end * FPS / SPEED) + FPS * 4) * SPEED / FPS, end)
    indices = [schedule(ep, report[key], clock) for ep, key in zip(episodes, ("policies", "servo"))]
    wave = out.with_suffix(".wav")
    mix(wave, [episodes[0]["frames"][i] for i in indices[0]], FPS)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(wave),
        "-c:v",
        "libx264",
        "-threads",
        "8",
        "-crf",
        "16",
        "-preset",
        "fast",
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
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for now, pair in zip(clock, zip(*indices)):
            writer.stdin.write(draw(source, episodes, report, pair, now, end).tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("benchmarks/booth"))
    parser.add_argument("--views", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    episodes = [load_take(args.input / k) for k in ("policies", "servo")]
    report = compare(*episodes, args.evidence or args.input)
    print(json.dumps(report, indent=2))
    if args.out:
        film(args.views or args.input, episodes, report, args.out)
