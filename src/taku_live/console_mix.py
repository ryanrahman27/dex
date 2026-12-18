"""Two-deck transport and physical input tests, independent of the arm controller."""

import itertools
import math

import numpy as np

from .console_performance import PADS, SLIDE, kind


def filter_ticks(frames):
    """Count concurrent movement toward a bass handoff from A to B."""
    threshold = math.radians(0.05)
    return sum(
        1
        for prev, now in itertools.pairwise(frames)
        if now["skill"] == "swap"
        and now["both"]
        and now["score"]["filterA"] - prev["score"]["filterA"] > threshold
        and prev["score"]["filterB"] - now["score"]["filterB"] > threshold
    )


def assess(ep):
    checks = []
    for n, move in enumerate(ep["performance"]["moves"]):
        key = move["control"]
        k = kind(key)
        target = move["value"]
        if key == "bassSwap":
            trace = [f for f in ep["frames"] if f["segment"] == n]
            motion = [f for f in trace if f["skill"] == "swap" and f["both"]]
            simultaneous = filter_ticks(trace)
            for name, goal in (("filterA", target), ("filterB", 0.0)):
                arm = [f for f in trace if f["task"] == name]
                measured = math.degrees(trace[-1]["score"][name]) if trace else 0.0
                ok = bool(
                    arm
                    and arm[-1]["skill"] == "retract"
                    and arm[-1]["gap"] > 0.030
                    and simultaneous >= 3
                    and abs(measured - goal) <= 4
                    and all(abs(f["score"]["cross"]) <= 0.25 * SLIDE for f in motion)
                )
                checks.append(
                    {
                        "control": name,
                        "value": goal,
                        "measured": round(measured, 3),
                        "paired_ticks": simultaneous,
                        "passed": ok,
                    }
                )
            continue
        part = "jog" + key[-1] if k == "align" else key
        frames = [f for f in ep["frames"] if f["segment"] == n and f.get("task", part) == part]
        finished = bool(
            frames and frames[-1]["skill"] in ("retract", "wait") and frames[-1]["gap"] > 0.030
        )
        values = np.array([f["score"].get(part, 0) for f in frames] or [0.0])
        if k != "wait" and finished:
            wrist_key = "left_link6" if frames[-1].get("arm") == "left" else "link6"
            p, r = frames[-1]["poses"][wrist_key]
            wrist = np.asarray(p) + np.asarray(r) @ [-0.02852, 0.0, -0.247527]
            finished = wrist[2] > 0.748
        if k in PADS:
            measured = -1000 * min(values)
            ok = 7 <= measured <= 10 and abs(values[-1]) < 0.0005
        elif k == "align":
            # Wheel-only matching can legitimately hold an aligned beat.
            # Check physical grip and release here. Score beat offset from audio separately.
            measured = math.degrees(float(values[-1] - values[0]))
            ok = ep.get("sensory") and any(
                f["skill"] == "grasp" and 0.010 < f["gap"] < 0.030 and f.get("nudge")
                for f in frames
            )
        elif k == "jog":
            diffs = np.diff(np.unwrap(values))
            forward = float(np.maximum(diffs, 0).sum())
            rewind = float(-np.minimum(diffs, 0).sum())
            measured = math.degrees(min(forward, rewind))
            # Reject a single large sweep passed off as multiple scratches.
            phase = 0
            angle = np.degrees(np.unwrap(values) - values[0])
            for pos in angle:
                if phase % 2 == 0 and pos <= -20 or phase % 2 == 1 and pos >= 20:
                    phase += 1
            ok = measured > target * 35 and phase == 2 * target and abs(angle[-1]) < 12
        elif k == "filter":
            measured = math.degrees(values[-1])
            ok = abs(measured - target) <= 4
        elif k == "wait":
            measured = len(frames)
            ok = measured > 0
        else:
            measured = values[-1] / SLIDE
            measured = 50 + 50 * measured if k == "cross" else 10 * measured
            ok = abs(measured - target) <= (4.0 if k == "cross" else 0.8)
        checks.append(
            {
                "control": key,
                "value": target,
                "measured": round(float(measured), 3),
                "passed": bool(finished and ok),
            }
        )
    observed = transport(ep["frames"], ep["performance"]["bpm"])
    switches = [p for row in observed for p in row["events"]]
    requested = [m["control"] for m in ep["performance"]["moves"] if kind(m["control"]) in PADS]
    return {
        "checks": checks,
        "buttons_match": switches == requested,
        "passed": all(c["passed"] for c in checks) and switches == requested,
    }


HZ = 30
RATE = 48000
TICK = RATE // HZ


def transport(frames, bpm):
    """Interpret sensor readings alone. Track position is in beats from its downbeat."""
    deck = [
        {
            "play": (i == 0),
            "head": 0.0,
            "vinyl": None,
            "echo": False,
            "loop": None,
            "speed": float(b),
            "sync": False,
        }
        for i, b in enumerate(bpm)
    ]
    held = set()
    previous = frames[0]["score"]
    rows = []
    for tick, frame in enumerate(frames):
        s = frame["score"]
        row = {
            "tick": tick,
            "cross": float(np.clip(0.5 + 0.5 * s["cross"] / SLIDE, 0, 1)),
            "events": [],
        }
        for i, side in enumerate(("A", "B")):
            d = deck[i]
            other = deck[1 - i]
            for pad in PADS:
                key = pad + side
                if s[key] > -0.003:
                    held.discard(key)
                if s[key] > -0.007 or key in held:
                    continue
                held.add(key)
                row["events"].append(key)
                if pad == "play":
                    d["play"] = not d["play"]
                elif pad == "cue":
                    d.update(play=False, head=0.0, loop=None, vinyl=None, sync=False)
                elif pad == "sync":
                    other["sync"] = False
                    d["sync"] = True
                    d["speed"] = other["speed"]
                    # Retain the incoming phrase, align its next beat to the master.
                    d["head"] = max(0, round(d["head"] - other["head"] % 1)) + other["head"] % 1
                elif pad == "loop":
                    d["loop"] = math.floor(d["head"]) if d["loop"] is None else None
                else:
                    d["echo"] = not d["echo"]
            if abs(s["pitch" + side] - previous["pitch" + side]) > 0.00004:
                d["sync"] = False
            if not d["sync"]:
                d["speed"] = float(bpm[i] * (1 + 0.1 * np.clip(s["pitch" + side] / SLIDE, -1, 1)))
        for i, side in enumerate(("A", "B")):
            d = deck[i]
            if d["sync"]:
                d["speed"] = deck[1 - i]["speed"]
            angle = s["jog" + side] - previous["jog" + side]
            angle = math.atan2(math.sin(angle), math.cos(angle))
            scratch = abs(angle) > 0.004
            if scratch:
                if d["vinyl"] is None:
                    d["vinyl"] = d["head"]
                start = d["vinyl"]
                # 33 1/3 rpm jog sensitivity. Negative wheel motion reads samples backwards.
                end = start + angle / (2 * math.pi) * 1.8 * bpm[i] / 60
                d["vinyl"] = end
            else:
                d["vinyl"] = None
                start = d["head"]
                end = start + d["speed"] / (60 * HZ) * int(d["play"])
            row[side] = {
                "beat": d["head"],
                "start": start,
                "end": end,
                "bpm": d["speed"],
                "playing": d["play"],
                "scratch": scratch,
                "sync": d["sync"],
                "echo": d["echo"],
                "loop": d["loop"] is not None,
                "filter": math.degrees(s["filter" + side]),
            }
            if d["play"]:
                d["head"] += d["speed"] / (60 * HZ)
            if d["loop"] is not None and d["head"] >= d["loop"] + 4:
                d["head"] -= 4
        row["phase_error"] = abs((row["A"]["beat"] - row["B"]["beat"] + 0.5) % 1 - 0.5)
        rows.append(row)
        previous = s
    return rows


def measures(rows):
    aligned = [
        r
        for r in rows
        if r["A"]["playing"] and r["B"]["playing"] and (r["A"]["sync"] or r["B"]["sync"])
    ]
    return {
        "events": [{"tick": r["tick"], "control": e} for r in rows for e in r["events"]],
        "matched_seconds": round(len(aligned) / HZ, 3),
        "max_grid_error_beats": max((r["phase_error"] for r in aligned), default=None),
        "max_bpm_error": max((abs(r["A"]["bpm"] - r["B"]["bpm"]) for r in aligned), default=None),
        "overlap_seconds": round(
            sum(0.05 < r["cross"] < 0.95 and r["A"]["playing"] and r["B"]["playing"] for r in rows)
            / HZ,
            3,
        ),
        "reverse_ticks": {k: sum(r[k]["end"] < r[k]["start"] for r in rows) for k in ("A", "B")},
        "final_percent": round(rows[-1]["cross"] * 100, 3),
    }


def edit_timeline(frames, bpm, intro=90, outro=180):
    # Back-time deck A from the first recorded beat. Do not alter the take's timing.
    rows = transport(frames + frames[-1:] * outro, bpm)
    lead = []
    for i in range(-intro, 0):
        beat = i * bpm[0] / (60 * HZ)
        lead.append(
            {
                **rows[0],
                "tick": i,
                "A": {
                    **rows[0]["A"],
                    "beat": beat,
                    "start": beat,
                    "end": beat + bpm[0] / (60 * HZ),
                },
                "events": [],
            }
        )
    return lead + rows
