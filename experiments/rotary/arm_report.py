"""Collect all predeclared held-out trials, including initialization and vision failures."""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from taku_live.arm_scene import DESIGNS
from taku_live.rotary import WEIGHTS

CASES = {
    "base": (71344, 60, []),
    "long": (82070, 28, ["--long"]),
    "disturbed": (90400, 26, ["--kick"]),
    "fixed": (96710, 32, ["--goal", "45"]),
    "negative": (105312, 32, ["--goal", "-30"]),
    "independent": (110310, 40, ["--independent"]),
    "blanksurvey": (71344, 6, ["--blind", "survey"]),
    "blankpalm": (71344, 6, ["--blind", "palm"]),
}


def evaluate(root, jobs):
    script = Path(__file__).with_name("arm_eval.py")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = []
        for case, (seed, count, flags) in CASES.items():
            for design in DESIGNS:
                command = [
                    sys.executable,
                    str(script),
                    design,
                    "--seed",
                    str(seed),
                    "--count",
                    str(count),
                    "--out",
                    str(root / case),
                    "--noise",
                    "8",
                    *flags,
                ]
                pending.append(pool.submit(subprocess.run, command, check=True))
        for job in pending:
            job.result()


def summarize(root, out):
    out.mkdir(parents=True, exist_ok=True)
    report = {"mujoco": mujoco.__version__, "noise": 8, "sha256": {}, "cases": {}}
    for filename in ("survey.npz", "palm.npz", "weights.npz"):
        report["sha256"][filename] = hashlib.sha256(
            WEIGHTS.with_name(filename).read_bytes()
        ).hexdigest()
    for case, (seed, count, _flags) in CASES.items():
        batch = []
        for design in DESIGNS:
            rows = [
                json.loads(s)
                for s in (root / case / f"{design}-{seed}.jsonl").read_text().splitlines()
            ]
            if [r["seed"] for r in rows] != list(range(seed, seed + count)) or any(
                r["design"] != design for r in rows
            ):
                raise ValueError(f"Missing or duplicate trials in {case} {design}")
            batch.extend(rows)
        (out / (case + ".jsonl")).write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in batch), encoding="utf-8"
        )
        row = {
            "trials": len(batch),
            "first_seed": seed,
            "seed_count": count,
            "pass": sum(r["passed"] for r in batch),
            "by_design": {d: sum(r["passed"] and r["design"] == d for r in batch) for d in DESIGNS},
        }
        if not case.startswith("blank"):
            row["grasped"] = sum(bool(r.get("grasped")) for r in batch)
            row["released"] = sum(bool(r.get("released")) for r in batch)
            row["multicycle"] = sum(r.get("cycles", 0) > 1 for r in batch)
            row["lowered_starts"] = sum(
                r["requested_z"] != r["home"][2] for r in batch if "home" in r
            )
            row["median_p95_max"] = {}
            for key in (
                "survey_mm",
                "refined_mm",
                "approach_mm",
                "error",
                "read_mae",
                "bilateral_ms",
                "compression_mm",
            ):
                values = [r[key] for r in batch if r.get(key) is not None]
                if values:
                    row["median_p95_max"][key] = (
                        np.quantile(values, [0.5, 0.95, 1]).round(4).tolist()
                    )
        report["cases"][case] = row
        print(case, row["pass"], row["trials"], row.get("median_p95_max", {}).get("error"))
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("runs/arm-report"))
    p.add_argument(
        "--jobs", type=int, default=0, help="Run all cases with N workers before summarizing"
    )
    args = p.parse_args()
    if args.jobs:
        evaluate(args.root, args.jobs)
    summarize(args.root, args.out)
