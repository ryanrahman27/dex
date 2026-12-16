"""Terminal entry points for local operation and reproducible experiments."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import mujoco as mj

from .evaluation import evaluate, sort
from .recording import Recorder, replay
from .runtime import BUNDLED, Runtime
from .scene import CAMERAS, compile_scene


def parser():
    root = argparse.ArgumentParser(prog="taku")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "inspect", help="Print the compiled workcell's joint, site and actuator maps"
    )
    for name in ("demo", "serve", "evaluate"):
        sub = commands.add_parser(name)
        backend = sub.add_mutually_exclusive_group()
        backend.add_argument("--classical", action="store_true")
        backend.add_argument("--checkpoints", type=Path, default=BUNDLED)
        sub.add_argument("--seed", type=int, default=20000 if name == "evaluate" else 42)
        sub.add_argument("--out", type=Path)
        if name == "demo":
            sub.add_argument("--reverse", action="store_true")
            sub.add_argument("--video", action="store_true")
        if name == "serve":
            sub.add_argument("--port", type=int, default=8000)
            sub.add_argument("--developer", action="store_true")
        if name == "evaluate":
            sub.add_argument("--count", type=int, default=10)
    sub = commands.add_parser("replay")
    sub.add_argument("folder", type=Path)
    sub.add_argument("--camera", choices=CAMERAS, default="overview")
    sub = commands.add_parser("train")
    sub.add_argument("--out", type=Path, default=Path("runs/trained"))
    sub.add_argument("--skill", choices=("pick", "place", "both"), default="both")
    for name, value in {
        "seed": 73,
        "generations": 6,
        "population": 14,
        "trials": 4,
        "workers": 4,
    }.items():
        sub.add_argument("--" + name, type=int, default=value)
    return root


def main():
    args = parser().parse_args()
    if args.command == "replay":
        print(replay(args.folder, args.camera))
        return
    if args.command == "inspect":
        m = compile_scene()
        print("MuJoCo", mj.mj_versionString(), "timestep", m.opt.timestep)
        for kind, n in (
            ("joint", m.njnt),
            ("actuator", m.nu),
            ("site", m.nsite),
            ("camera", m.ncam),
        ):
            for i in range(n):
                entry = getattr(m, kind)(i)
                print(kind, i, entry.name, entry.ctrlrange if kind == "actuator" else "")
        return
    if args.seed < 0:
        raise SystemExit("Choose a nonnegative seed")
    if args.command == "train":
        from .training import train

        for skill in ("pick", "place") if args.skill == "both" else [args.skill]:
            train(
                args.out,
                skill,
                args.seed,
                args.generations,
                args.population,
                args.trials,
                args.workers,
            )
        return
    checkpoints = None if args.classical else args.checkpoints
    if args.command == "evaluate":
        if args.count < 1:
            raise SystemExit("Choose a positive trial count")
        report = evaluate(args.seed, args.count, checkpoints)
        output = args.out or Path("runs/evaluation.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        for group in ("sorting", "recovery"):
            print(group, sum(t["success"] for t in report[group]), "/", len(report[group]))
        print(output)
        return
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    folder = args.out or Path("runs") / (stamp + "-" + uuid4().hex[:6])
    recorder = Recorder(folder)
    print("Recording to", folder, flush=True)
    try:
        rt = Runtime(args.seed, checkpoints, recorder=recorder)
        if args.command == "serve":
            from .server import serve

            serve(rt, args.port, args.developer)
            return
        result = sort(rt, args.reverse)
        print(json.dumps(result, indent=2))
        for _ in range(50):
            rt.tick()
    finally:
        recorder.close()
    if args.video:
        print(replay(folder))
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
