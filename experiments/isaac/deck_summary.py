"""Score a full, contiguous deck_trial sweep, counting skipped motions as failures."""

import argparse
import json
from pathlib import Path

GESTURES = (
    ("playB", 0),
    ("pitchB", -6.25),
    ("filterA", 24),
    ("cross", 40),
    ("cross", 100),
    ("cueA", 0),
)


def summarize(folder, seed, count):
    if count <= 0:
        raise ValueError("Empty trial range")
    failed = []
    hits = [0] * len(GESTURES)
    missing = 0
    ablation = None
    for index in range(seed, seed + count):
        trial = json.loads((folder / str(index) / "trial.json").read_text())
        if ablation is None:
            ablation = trial["ablation"]
        checks = trial["checks"]
        if trial["seed"] != index or trial["ablation"] != ablation or len(checks) > len(hits):
            raise ValueError(f"Inconsistent trial {index}")
        missing += len(hits) - len(checks)
        for i, check in enumerate(checks):
            if (check["control"], check["value"]) != GESTURES[i]:
                raise ValueError(f"Unexpected request on {index}, step {i + 1}")
            hits[i] += int(check["passed"] is True)
        if not (
            trial["passed"]
            and trial.get("buttons_match")
            and len(checks) == len(hits)
            and all(c["passed"] for c in checks)
        ):
            failed.append(index)
    return {
        "ablation": ablation,
        "first_seed": seed,
        "trials": count,
        "complete": count - len(failed),
        "failed_seeds": failed,
        "steps": count * len(hits),
        "passed_steps": sum(hits),
        "unscored_steps": missing,
        "hits": {f"{key} {target}": n for (key, target), n in zip(GESTURES, hits)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder, args.seed, args.count), indent=2))
