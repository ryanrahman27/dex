"""Audit a two-hand session from the microphone estimates and recorded PhysX inputs."""

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

from taku_live.console_mix import assess
from taku_live.console_performance import SLIDE
from taku_live.console_radio import HZ, Radio, wrap
from taku_live.console_score import load_take


def stats(values):
    return dict(
        zip(("median", "p95", "max"), np.round(np.percentile(values, [50, 95, 100]), 3).tolist())
    )


def measure(rows, ep, reference=None):
    """For uninterrupted forward play only. Scratch is slip mode over the running clocks."""
    frames = ep["frames"][1:]
    if not ep.get("dual") or not assess(ep)["passed"]:
        raise ValueError("Need a complete bimanual episode")
    if [s for row in rows for s in row["inputs"]] != [f["score"] for f in frames]:
        raise ValueError("Motion and audio traces differ")
    # Require motion of BOTH physical controls on one and the same step.
    together = moved = 0
    for prev, now in itertools.pairwise(frames):
        if now["both"] and now["skill"] == "blend":
            together += 1
            wheel = "jogB" if now["arm"] == "right" else "jogA"
            moved += int(
                abs(now["score"][wheel] - prev["score"][wheel]) > 0.0001
                and abs(now["score"]["cross"] - prev["score"]["cross"]) > 0.00001
            )
    errors = []
    absolute = []
    if reference:
        tempos, cues = reference
        clocks = np.array(cues, dtype=float)
        speed = 1.0
        wheel = 0.0
        cursor = iter(frames)
    for row in rows:
        m = row["meters"]
        if reference:
            if m.get("follower", "B") != "B" or any(m.get("loop", [])):
                raise ValueError("Reference assumes B follows A without looping")
            for reading in row["inputs"]:
                frame = next(cursor)
                speed = 1 + 0.1 * np.clip(reading["pitchB"] / SLIDE, -1, 1)
                delta = reading["jogB"] - wheel
                wheel = reading["jogB"]
                if frame["nudge"] and m["playing"][1]:
                    clocks[1] += np.degrees(delta) / 200
            clocks += np.array(m["playing"]) * [1.0, speed] / HZ
        if m["match"] and 5 < m["mix"] < 95 and all(m["playing"]):
            errors.append(abs(m["phase"]) * 60000 / m["bpm"][0])
            if reference:
                # Independent constant-period check. Neither estimated phase nor
                # estimated tempo goes into this computation. 200 degrees/second.
                beats_a = clocks[0] * tempos[0] / 60
                beats_b = clocks[1] * tempos[1] / 60
                absolute.append(abs(wrap(beats_b - beats_a)) * 60000 / tempos[0])
    if not moved or not errors:
        raise ValueError("No simultaneous control or no matched transition")
    return {
        "seed": ep["seed"],
        "seconds": len(rows) / HZ,
        "matched_overlap_s": len(errors) / HZ,
        "estimated_ms": stats(errors),
        **({"reference_ms": stats(absolute)} if absolute else {}),
        "min_tip_distance_mm": round(1000 * min(f["separation"] for f in frames), 1),
        "together_steps": together,
        "both_controls_moved": moved,
        "frames": len(frames),
        "mechanisms": assess(ep)["checks"],
    }


def reproduce(rows, ep, sources):
    """Blind replay for the released set. No phase, feedback or orchestration calls."""
    mixer = Radio(sources)
    frames = iter(ep["frames"][1:])
    for row in rows:
        for _ in row["inputs"]:
            f = next(frames)
            mixer.apply(f["score"], f["nudge"])
        yield mixer.render().tobytes()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path, default=Path("benchmarks/duet"))
    parser.add_argument(
        "--records", type=Path, help="Also verify the stereo mix against the source recordings"
    )
    args = parser.parse_args()
    with gzip.open(args.path / "timeline.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    ep = load_take(args.path)
    result = measure(rows, ep, ((120, 128), (36, 36)))
    if args.records:
        import wave

        from experiments.isaac.performance_sound import decode

        sources = [
            decode(args.records / (isrc + ".mp3")) for isrc in ("USUAN1100240", "USUAN1500026")
        ]
        with wave.open(str(args.path / "master.wav")) as audio:
            actual = audio.readframes(audio.getnframes())
        if b"".join(reproduce(rows, ep, sources)) != actual:
            raise ValueError(
                "Master differs from physical replay. Check decoder version and source files."
            )
        result["pcm_identical"] = True
    print(json.dumps(result, indent=2))
