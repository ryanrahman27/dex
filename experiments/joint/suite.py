"""Run the direct actor's seeded regression suite and keep every outcome."""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from taku_live.arm_scene import DESIGNS
from taku_live.joint_policy import DIRECT
from taku_live.rotary import WEIGHTS

CASES = {
    "random": (173300, 44, []),
    "long": (175300, 22, ["--long"]),
    "knock": (177300, 20, ["--kick"]),
    "slide": (179300, 24, ["--slide"]),
    "fixed": (181300, 18, ["--goal", "45"]),
    "blank-survey": (173300, 3, ["--blind", "survey"]),
    "blank-palm": (173300, 3, ["--blind", "palm"]),
}


def summarize(rows):
    metrics = {}
    for k in (
        "error",
        "survey_mm",
        "refined_mm",
        "approach_mm",
        "read_mae",
        "bilateral_ms",
        "withdraw_mm",
        "palm_updates",
    ):
        values = [r[k] for r in rows if r.get(k) is not None]
        if values:
            metrics[k] = np.quantile(values, [0.5, 0.95, 1]).round(4).tolist()
    return {
        "trials": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "failures": [[r["seed"], r["design"]] for r in rows if not r["passed"]],
        "grasped": sum(bool(r.get("grasped")) for r in rows),
        "multiple_grasps": sum(r.get("cycles", 0) > 1 for r in rows),
        "side_camera": sum(r.get("view") == "side" for r in rows),
        "by_design": {d: sum(r["passed"] and r["design"] == d for r in rows) for d in DESIGNS},
        "median_p95_max": metrics,
    }


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    inputs = [
        a.weights / f"{part}.npz" for part in ("motor", "reach", "reader", "starts", "survey")
    ]
    inputs.extend([WEIGHTS, WEIGHTS.with_name("palm.npz")])
    report = {
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "noise": 8,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "cases": {},
    }
    commands = []
    for case, (seed, count, flags) in CASES.items():
        for design in DESIGNS:
            commands.append(
                [
                    sys.executable,
                    str(Path(__file__).with_name("evaluate.py")),
                    design,
                    "--seed",
                    str(seed),
                    "--count",
                    str(count),
                    "--weights",
                    str(a.weights),
                    "--out",
                    str(a.out / "parts" / case),
                    *flags,
                ]
            )
    if a.jobs:
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            jobs = [pool.submit(subprocess.run, cmd, check=True) for cmd in commands]
            for job in jobs:
                job.result()
    all_rows = []
    for case, (seed, count, _) in CASES.items():
        rows = []
        for design in DESIGNS:
            lines = (a.out / "parts" / case / f"{design}-{seed}.jsonl").read_text().splitlines()
            batch = [json.loads(line) for line in lines]
            if [(r["seed"], r["design"]) for r in batch] != [
                (s, design) for s in range(seed, seed + count)
            ]:
                raise ValueError(f"incomplete {case} {design}")
            rows.extend(batch)
        (a.out / f"{case}.jsonl").write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8"
        )
        if not case.startswith("blank"):
            all_rows.extend(rows)
        report["cases"][case] = summarize(rows)
        print(case, report["cases"][case]["passed"], len(rows))
    report["overall"] = summarize(all_rows)
    (a.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=DIRECT)
    p.add_argument("--out", type=Path, default=Path("runs/joint-eval"))
    p.add_argument("--jobs", type=int, default=1, help="0 merges previously collected parts")
    run(p.parse_args())
