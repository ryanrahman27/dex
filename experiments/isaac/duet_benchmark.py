"""Audit a two-hand session from the microphone estimates and recorded PhysX inputs."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.isaac.film_motion import read_rows
from taku_live.console_mix import assess, filter_ticks
from taku_live.console_performance import SLIDE
from taku_live.console_radio import HZ, Radio, wrap
from taku_live.console_score import load_take


def stats(values):
    return dict(
        zip(("median", "p95", "max"), np.round(np.percentile(values, [50, 95, 100]), 3).tolist())
    )


def measure(rows, ep, reference=None, *, allow_hold=False):
    """For uninterrupted forward play only. Scratch is slip mode over the running clocks."""
    frames = ep["frames"][1:]
    if not ep.get("dual") or not assess(ep)["passed"]:
        raise ValueError("Need a complete bimanual episode")
    if [s for row in rows for s in row["inputs"]] != [f["score"] for f in frames]:
        raise ValueError("Motion and audio traces differ")
    # Require motion of BOTH physical controls on one and the same step.
    together = moved = 0
    paired = filter_ticks(frames) if ep.get("bass_swap") else 0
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
    if not together or not errors or (not moved and not paired and not allow_hold):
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
        **({"paired_filter_ticks": paired} if ep.get("bass_swap") else {}),
        "frames": len(frames),
        "mechanisms": assess(ep)["checks"],
    }


def reproduce(rows, ep, sources, *, cue_b=None):
    """Blind replay for the released set. No phase, feedback or orchestration calls."""
    mixer = Radio(sources, cue_b=cue_b, smooth_filters=ep.get("bass_swap", False))
    frames = iter(ep["frames"][1:])
    for row in rows:
        for _ in row["inputs"]:
            f = next(frames)
            mixer.apply(f["score"], f["nudge"])
        for side, deck in zip("AB", mixer.decks):
            active = row.get("active") or {}
            deck.contact = active.get("control") == "jog" + side and row.get("skill") in (
                "scratch",
                "return",
            )
        yield mixer.render().tobytes()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path, default=Path("benchmarks/duet"))
    parser.add_argument(
        "--allow-hold",
        action="store_true",
        help="Also report timing for takes with a stationary second hand during the fade",
    )
    audio_source = parser.add_mutually_exclusive_group()
    audio_source.add_argument(
        "--records", type=Path, help="Also verify the stereo mix against the source recordings"
    )
    audio_source.add_argument(
        "--tracks", type=Path, nargs=2, help="Original audio files or decoded 48 kHz stereo arrays"
    )
    args = parser.parse_args()
    rows = read_rows(args.path)
    ep = load_take(args.path)
    reference = None if ep.get("bass_swap") or args.tracks else ((120, 128), (36, 36))
    result = measure(rows, ep, reference, allow_hold=args.allow_hold)
    if args.records or args.tracks:
        import wave

        from experiments.isaac.performance_sound import decode

        paths = args.tracks or [
            args.records / (s + ".mp3") for s in ("USUAN1100240", "USUAN1500026")
        ]
        sources = [
            np.load(p, mmap_mode="r", allow_pickle=False) if p.suffix == ".npy" else decode(p)
            for p in paths
        ]
        cue_b = None
        if args.tracks:
            report = json.loads((args.path / "report.json").read_text())
            cue_b = report["cue_seconds"][1] if report.get("explicit_cue_b", True) else None
        with wave.open(str(args.path / "master.wav")) as audio:
            actual = audio.readframes(audio.getnframes())
        if b"".join(reproduce(rows, ep, sources, cue_b=cue_b)) != actual:
            raise ValueError(
                "Master differs from physical replay. Check decoder version and source files."
            )
        result["pcm_identical"] = True
    print(json.dumps(result, indent=2))
