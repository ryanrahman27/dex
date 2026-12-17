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


RGB_CASES = [
    (920, "prototype", -7, 33),
    (921, "loft", 17, 74),
    (922, "gallery", 0, 32),
    (923, "prototype", 30, 83),
    (924, "loft", -20, 27),
    (925, "gallery", 32, 61),
    (926, "prototype", 25, 63),
    (927, "loft", 32, 23),
]


FRESH_CASES = [
    (1541, "prototype", 25, 68),
    (1542, "gallery", -24, 72),
    (1543, "loft", 40, 32),
    (1544, "gallery", 20, 29),
    (1545, "loft", -33, 61),
    (1546, "prototype", -16, 26),
]


HOLDOUT_CASES = [
    (3010, "gallery", -12, 45),
    (3011, "prototype", 31, 33),
    (3012, "loft", -27, 79),
    (3013, "loft", 9, 35),
    (3014, "gallery", 28, 67),
    (3015, "prototype", -30, 57),
]


def collect(
    root,
    start,
    rgb=False,
    weights=None,
    profile="adaptive",
    fresh=False,
    recover=False,
    holdout=False,
):
    results = []
    if holdout:
        cases = HOLDOUT_CASES
    elif fresh:
        cases = FRESH_CASES
    elif rgb:
        cases = RGB_CASES
    else:
        cases = CASES
    for seed, design, angle, level in cases:
        folder = root / str(seed)
        if start:
            script = Path(__file__).with_name("run.py")
            folder.mkdir(parents=True, exist_ok=False)
            with (folder / "launch.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--rgb" if rgb else "--depth",
                        "--profile",
                        profile,
                        *(["--recover-obstruction"] if recover else []),
                        *(["--weights", str(weights)] if weights else []),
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
            if bool(data.get("recover_obstruction")) != recover:
                raise ValueError("Recovery mode mismatch")
            if rgb and data.get("profile", "film") != profile:
                raise ValueError("Profile mismatch")
            if bool(data.get("rgb")) != rgb:
                raise ValueError("Controller mismatch")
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
    parser.add_argument("--rgb", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--holdout", action="store_true", help="Use the final six recovery evaluation cases"
    )
    selection.add_argument("--fresh", action="store_true", help="Use the six independent RGB cases")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--recover-obstruction", action="store_true")
    parser.add_argument("--profile", choices=("film", "guarded", "adaptive"), default="adaptive")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    rows = collect(
        args.out,
        not args.rescore,
        args.rgb or args.fresh or args.recover_obstruction or args.holdout,
        args.weights,
        args.profile,
        args.fresh,
        args.recover_obstruction,
        args.holdout,
    )
    print(f"{sum(r['passed'] for r in rows)} / {len(rows)}")
    sys.exit(0 if all(r["passed"] for r in rows) else 1)
