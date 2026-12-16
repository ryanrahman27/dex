"""Benchmark visual transfers. The actor receives no fixture transforms or contact labels."""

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
from taku_live.runtime import BUNDLED
from taku_live.transfer import TRANSFER, TransferNet
from taku_live.transfer_trials import CASES, STRESS, laboratory, trial
from taku_live.workcells import HELD_OUT, PROFILES

DIRECT = BUNDLED / "direct" / "direct.npz"


def group(job):
    profile, path, start, count, cases, baseline, freeze, projection = job
    pick = AdaptiveNet()
    net = TransferNet(path)
    direct = DirectNet(DIRECT) if baseline else None
    with laboratory(profile) as lab:
        return [
            trial(
                lab,
                pick,
                net,
                seed,
                case,
                baseline=direct,
                freeze_center=freeze,
                projection=projection,
            )
            for seed in range(start, start + count)
            for case in cases
        ]


def evaluate(args):
    start = perf_counter()
    batch = max(1, int(np.ceil(args.count / max(1, args.workers // len(args.profiles)))))
    jobs = [
        (
            p,
            args.policy,
            args.seed + j,
            min(batch, args.count - j),
            args.cases,
            args.baseline,
            args.freeze_center,
            args.projection,
        )
        for p in args.profiles
        for j in range(0, args.count, batch)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for results in pool.map(group, jobs) for r in results]
    checkpoints = {
        "pick": CHECKPOINT,
        "recovery": args.policy,
        "place": DIRECT if args.baseline else args.policy,
    }
    report = {
        "engine": mj.mj_versionString(),
        "projection": "off" if args.baseline else args.projection,
        "backend": "fixed-place"
        if args.baseline
        else "initial-center"
        if args.freeze_center
        else "reactive",
        "sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in checkpoints.items()},
        "workers": args.workers,
        "elapsed_s": round(perf_counter() - start, 2),
        "trials": rows,
    }
    for case in args.cases:
        subset = [r for r in rows if r["case"] == case]
        failures = [
            (r["profile"], r["seed"], r["steps"][-1].get("place", r["steps"][-1]["pick"]))
            for r in subset
            if not r["success"]
        ]
        print(case, len(subset) - len(failures), "/", len(subset), "failures", failures[:6])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=71000)
    p.add_argument("--count", type=int, default=8, help="Trials per profile and case")
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=HELD_OUT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cases", nargs="+", choices=(*CASES, *STRESS), default=CASES)
    p.add_argument("--policy", type=Path, default=TRANSFER)
    p.set_defaults(projection="clearance")
    reach = p.add_mutually_exclusive_group()
    reach.add_argument(
        "--no-projection",
        dest="projection",
        action="store_const",
        const="off",
        help="Disable learned release feasibility check",
    )
    reach.add_argument(
        "--radial",
        dest="projection",
        action="store_const",
        const="radial",
        help="Compare with equal correction weights along both axes",
    )
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument(
        "--freeze-center",
        action="store_true",
        help="Freeze only the tray position at the first observation",
    )
    comparison.add_argument(
        "--baseline",
        action="store_true",
        help="Use the fixed placement decoder with the same picker",
    )
    p.add_argument("--out", type=Path, default=Path("runs/transfers.json"))
    args = p.parse_args()
    if args.count < 1 or args.workers < 1 or args.seed < 0:
        p.error("Expected positive counts and nonnegative seed")
    evaluate(args)
