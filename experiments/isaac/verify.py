"""Small, fixed cross-design check. Include unsuccessful trials in the output."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from taku_live.console_score import grade, load_take

CASES = [
    (221, "studio", 15, 64),
    (222, "night", 12, 65),
    (223, "field", 10, 21),
    (224, "prototype", 60, 84),
    (225, "studio", -12, 28),
    (226, "field", 15, 56),
    (227, "night", 32, 50),
    (228, "prototype", 17, 33),
]


def collect(root, start):
    results = []
    for seed, design, angle, level in CASES:
        folder = root / str(seed)
        if start:
            script = Path(__file__).with_name("run.py")
            folder.mkdir(parents=True, exist_ok=False)
            with (folder / "launch.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--seed",
                        str(seed),
                        "--style",
                        design,
                        "--angle",
                        str(angle),
                        "--level",
                        str(level),
                        "--out",
                        str(folder),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        try:
            data = load_take(folder)
            if (data["seed"], data["style"], data["angle"], data["level"]) != (
                seed,
                design,
                angle,
                level,
            ):
                raise ValueError(f"Unexpected take metadata for seed {seed}")
            result = grade(data)
            result["last_phase"] = data["frames"][-1]["task"] + "/" + data["frames"][-1]["skill"]
        except (FileNotFoundError, json.JSONDecodeError):
            result = {
                "seed": seed,
                "style": design,
                "passed": False,
                "last_phase": "missing recording",
            }
        results.append(result)
        print(seed, design, result["passed"], flush=True)
    root.mkdir(exist_ok=True, parents=True)
    (root / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/varied"))
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    rows = collect(args.out, not args.rescore)
    print(f"{sum(r['passed'] for r in rows)} / {len(rows)}")
    sys.exit(0 if all(r["passed"] for r in rows) else 1)
