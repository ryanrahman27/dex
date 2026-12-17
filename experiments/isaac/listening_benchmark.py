"""Offline reference clock and audio-only challenges. Known tempo is for scoring only."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from taku_live.console_listen import RATE, listen, pitch, target_pitch
from taku_live.console_radio import HZ, wrap

RECORDS = ["USUAN1100240", "USUAN1500026"]


def reference(path, tempos=(120, 128), cues=(36.0, 36.0)):
    with gzip.open(path / "timeline.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    # Requires uninterrupted playheads and a common beat origin.
    # Score the hidden running clocks, including during temporary vinyl displacement.
    heads = np.array(cues, dtype=float)
    error = []
    for row in rows:
        m = row["meters"]
        heads += np.array(m["playing"]) * [1 / HZ, (1 + 0.01 * (m["pitch"] + m["bend"])) / HZ]
        if 5 < m["mix"] < 95 and all(m["playing"]):
            error.append(
                abs(wrap(heads[1] * tempos[1] / 60 - heads[0] * tempos[0] / 60)) * 60000 / tempos[0]
            )
    return {
        "seconds": len(error) / HZ,
        "offset_ms": dict(
            zip(("median", "p95", "max"), np.round(np.percentile(error, [50, 95, 100]), 3).tolist())
        ),
    }


def variants(sources, n, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n):
        scale = rng.uniform(0.86, 1.13)
        shift = rng.uniform(-0.018, 0.018)
        heard = []
        truth = []
        for i, x in enumerate(sources):
            speed = scale + (shift if i else 0.0)
            start = rng.uniform(24, 80) * RATE
            pos = start + np.arange(12 * RATE) * speed
            clean = np.interp(
                pos - np.floor(start),
                np.arange(int(12 * RATE * speed) + 3),
                x[int(start) : int(start) + int(12 * RATE * speed) + 3].mean(1),
            )
            audio = clean + np.std(clean) * rng.uniform(0, 0.13) * rng.normal(size=len(clean))
            truth.append((120 if i == 0 else 128) * speed)
            try:
                heard.append(listen(audio)[0])
            except ValueError:
                heard.append(None)
        row = {
            "truth": np.round(truth, 3).tolist(),
            "estimated": [round(x, 3) if x else x for x in heard],
        }
        success = False
        if all(heard):
            try:
                physical = 1 + 0.01 * (target_pitch(*heard) + rng.uniform(-0.4, 0.4))
                phase = rng.uniform(-0.5, 0.5)
                residual = []
                for t in range(40):
                    noisy = wrap(phase + rng.normal(0, 0.005))
                    bend = np.clip(pitch(physical * heard[1] / heard[0] - 1, noisy), -0.06, 0.06)
                    phase = wrap(phase + ((physical + bend) * truth[1] - truth[0]) / 240.0)
                    if t >= 24:
                        residual.append(abs(phase) * 60000 / truth[0])
                row["median_ms"] = round(float(np.median(residual)), 3)
                success = max(abs(np.array(truth) - heard)) < 0.7 and row["median_ms"] < 20
            except ValueError:
                pass
        row["passed"] = bool(success)
        samples.append(row)
    return {
        "seed": seed,
        "trials": n,
        "passed": sum(x["passed"] for x in samples),
        "cases": samples,
    }


if __name__ == "__main__":
    from performance_sound import decode

    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=Path("assets/records"))
    ap.add_argument("--result", type=Path, default=Path("runs/listening.json"))
    args = ap.parse_args()
    xs = [decode(args.records / (k + ".mp3")) for k in RECORDS]
    test = variants(xs, 32, 88)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(
        json.dumps(
            {"reference": reference(Path("benchmarks/listening")), "variations": test}, indent=2
        )
        + "\n"
    )
    print("heard", test["passed"], "/", test["trials"])
