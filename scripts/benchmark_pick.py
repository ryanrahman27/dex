"""Paired, independent generalization trials for the adaptive and direct backends."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from taku_live.adaptive import CHECKPOINT, AdaptiveNet
from taku_live.neural import DirectNet
from taku_live.pick_trials import laboratory, trial
from taku_live.runtime import BUNDLED
from taku_live.transfer import TRANSFER, TransferNet
from taku_live.workcells import HELD_OUT, PROFILES

CASES = ("normal", "early", "late", "no_wrist", "restart", "palette")


def group(job):
    profile, path, start, count, cases, baseline, retry, recovery = job
    net = DirectNet(path) if baseline else AdaptiveNet(path)
    controller = TransferNet(recovery) if recovery else None
    with laboratory(profile) as lab:
        return [
            trial(lab, net, seed, case, baseline=baseline, retry=retry, recovery=controller)
            for seed in range(start, start + count)
            for case in cases
        ]


def evaluate(args):
    path = BUNDLED / "direct" / "direct.npz" if args.baseline else args.policy
    cases = args.cases or (("normal", "late") if args.baseline else CASES)
    if args.baseline and (args.retry or args.recovery or set(cases) - {"normal", "early", "late"}):
        raise ValueError("Direct supports normal, early and late")
    start = perf_counter()
    batch = max(1, int(np.ceil(args.count / max(1, args.workers // len(args.profiles)))))
    jobs = [
        (
            p,
            path,
            args.seed + j,
            min(batch, args.count - j),
            cases,
            args.baseline,
            args.retry,
            args.recovery,
        )
        for p in args.profiles
        for j in range(0, args.count, batch)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for trial_group in pool.map(group, jobs) for r in trial_group]
    report = {
        "engine": mj.mj_versionString(),
        "backend": "direct" if args.baseline else "adaptive",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "workers": args.workers,
        "retry": args.retry,
        **(
            {"recovery_sha256": hashlib.sha256(args.recovery.read_bytes()).hexdigest()}
            if args.recovery
            else {}
        ),
        "elapsed_s": round(perf_counter() - start, 2),
        "trials": rows,
    }
    for case in cases:
        subset = [r for r in rows if r["case"] == case]
        passes = sum(r["success"] for r in subset)
        print(
            case,
            passes,
            "/",
            len(subset),
            "median frames",
            np.median([r["frames"] for r in subset]),
            "failures",
            [(r["profile"], r["seed"], r["status"]) for r in subset if not r["success"]][:6],
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=51000)
    parser.add_argument("--count", type=int, default=8, help="Seeds per profile")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=HELD_OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--recovery", nargs="?", const=TRANSFER, type=Path)
    parser.add_argument("--retry", action="store_true", help="Allow one regrasp for an empty close")
    parser.add_argument("--cases", nargs="+", choices=(*CASES, "combined"))
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--policy", type=Path, default=CHECKPOINT)
    choice.add_argument("--baseline", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/pick-results.json"))
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or args.seed < 0:
        parser.error("Expected positive counts and nonnegative seed")
    evaluate(args)
