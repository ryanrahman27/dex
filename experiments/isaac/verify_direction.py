"""Verify continuous Astra inputs and dispatched actions from a local recording."""

import argparse
import base64
import gzip
import hashlib
import json
import wave
from pathlib import Path

from taku_live.console_conductor import MODEL, audition
from taku_live.console_headphones import validate_ear_state
from taku_live.console_radio import HZ, RATE, N


def verify(folder):
    report = json.loads((folder / "report.json").read_text())
    turns = report["decisions"]
    if not (report.get("continuous") and report["source"] == "astra" and turns):
        raise ValueError("Expected a continuous Astra session")
    by_ear = report.get("by_ear", False)
    if by_ear and report["instruction"]:
        raise ValueError("Unexpected musical brief")
    cue = (folder / "cue-b.pcm").read_bytes() if by_ear else b""
    path = folder / "timeline.jsonl"
    with path.open() if path.is_file() else gzip.open(folder / "timeline.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    with wave.open(str(folder / "master.wav")) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()) != (
            RATE,
            2,
            2,
            len(rows) * N,
        ):
            raise ValueError("Unexpected master format or length")
        pcm = f.readframes(f.getnframes())
    frontier = 0
    gaps = views = 0
    unique = set()
    dispatched = []
    revisions = []
    unanswered = []
    for n, turn in enumerate(turns, 1):
        if report.get("sensory"):
            if not by_ear:
                raise ValueError("Sensory direction requires by-ear mode")
            validate_ear_state(turn["controls"])
        if turn.get("error") == "APIConnectionError" and not {
            "action",
            "accepted",
            "applied",
            "audio_sha256",
        }.intersection(turn):
            # Failed calls give no proof of delivery. Only a later overlapping
            # successful request may provide coverage of this time interval.
            unanswered.append(n)
            continue
        if turn.get("model") != MODEL or "action" not in turn:
            raise ValueError(f"Unverified response at turn {n}")
        end = round(turn["at"] * HZ)
        start = end - round(turn["seconds"] * HZ)
        if not 0 <= start < end <= len(rows) or not turn["at"] <= turn["received"]:
            raise ValueError(f"Invalid clock at turn {n}")
        preview = b""
        if by_ear:
            if turn["images"] or turn["view_times"]:
                raise ValueError("Unexpected image input")
            if turn["cue_seconds"]:
                preview = cue
            if len(preview) != 4 * RATE * turn["cue_seconds"] or (
                turn["controls"]["cue_seconds"] != turn["cue_seconds"]
            ):
                raise ValueError("Invalid cue duration")
        clip = audition(pcm[4 * N * start : 4 * N * end], preview)
        if hashlib.sha256(clip).hexdigest() != turn["audio_sha256"]:
            raise ValueError(f"Audio mismatch at turn {n}")
        gaps += max(0, start - frontier)
        frontier = max(frontier, end)
        if not by_ear and (
            not turn["view_times"] or len(turn["view_times"]) != len(turn["images"])
        ):
            raise ValueError(f"Missing visual evidence at turn {n}")
        for label, digest in zip(turn["view_times"], turn["images"]):
            camera, at = label.split(" at ")
            tick = round(float(at.removesuffix("s")) * HZ)
            if camera not in ("scene", "wrist") or not 0 <= tick <= min(end, len(rows) - 1):
                raise ValueError(f"Invalid image time at turn {n}")
            raw = base64.b64decode(rows[tick].get(camera, ""), validate=True)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"{camera} mismatch at turn {n}")
            views += 1
            unique.add(digest)
        if "accepted" in turn:
            if turn["accepted"] < turn["received"]:
                raise ValueError(f"Gesture dispatched before response at turn {n}")
            if turn["action"]["control"] != "end":
                index = round(turn["accepted"] * HZ)
                if rows[index]["active"] != turn["action"]:
                    raise ValueError(f"Gesture mismatch at turn {n}")
                dispatched.append(turn["action"])
        if "applied" in turn:
            segment = turn["edit_segment"]
            index = round(turn["applied"] * HZ)
            if (
                not report.get("reactive")
                or "accepted" in turn
                or turn["applied"] < turn["received"]
                or segment != len(dispatched) - 1
                or segment < 0
                or not 0 <= index < len(rows)
                or rows[index]["completed"] != segment
                or rows[index]["active"] != turn["action"]
                or turn["action"]["control"] != dispatched[segment]["control"]
            ):
                raise ValueError(f"Invalid target change at turn {n}")
            revisions.append(
                {
                    "request": n,
                    "stage": turn["edit_stage"],
                    "at": turn["applied"],
                    "from": dispatched[segment],
                    "to": turn["action"],
                }
            )
            dispatched[segment] = turn["action"]
    if len(unanswered) == len(turns):
        raise ValueError("No verified response")
    if dispatched != [move["move"] for move in report["completed"]]:
        raise ValueError("Dispatched and completed gestures differ")
    return {
        "model": MODEL,
        "requests": len(turns),
        "unanswered": unanswered,
        "reviewed_until_s": frontier / HZ,
        "audio_gaps_s": gaps / HZ,
        "total_s": len(rows) / HZ,
        "image_inputs": views,
        "distinct_images": len(unique),
        "completed_gestures": dispatched,
        "revisions": revisions,
        "result": report["result"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    print(json.dumps(verify(parser.parse_args().session), indent=2))
