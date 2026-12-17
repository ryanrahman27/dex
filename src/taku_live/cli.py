"""Terminal entry points for local operation and reproducible experiments."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import mujoco as mj

from .evaluation import evaluate, sort
from .planner import DEFAULT_MODEL
from .recording import Recorder, replay
from .runtime import BUNDLED, Runtime
from .scene import CAMERAS, compile_scene


def parser():
    root = argparse.ArgumentParser(prog="taku")
    commands = root.add_subparsers(dest="command", required=True)
    from .workshop_language import ASTRA
    from .workshop_scene import PROFILES as WORKSHOP_PROFILES

    studio = commands.add_parser("workshop", help="Build, repair or dismantle an audio console")
    studio.add_argument("--start", default="---", help="Initial sockets in order. Use R G B or -")
    studio.add_argument("--goal", default="RGB", help="Desired three socket code, G means gold")
    studio.add_argument("--profile", choices=WORKSHOP_PROFILES, default="alloy")
    studio.add_argument("--seed", type=int, default=70)
    studio.add_argument("--controller", choices=("local", "openai"), default="local")
    studio.add_argument("--model", default=ASTRA)
    studio.add_argument("--prompt", help="Natural language order with --controller openai")
    studio.add_argument("--serve", action="store_true")
    studio.add_argument("--port", type=int, default=8012)
    studio.add_argument("--video", type=Path, help="Save the measured rollout as a movie")
    from .rotary_scene import DESIGNS

    dial = commands.add_parser("rotary", help="Run the markerless dial policy in MuJoCo 4")
    dial.add_argument("--design", choices=DESIGNS, default="graphite")
    dial.add_argument("--start", type=float, default=-32.0)
    dial.add_argument("--goal", type=float, default=41.0)
    dial.add_argument("--noise", type=int, default=6)
    dial.add_argument("--kick", action="store_true")
    dial.add_argument("--shift", action="store_true", help="Move the camera 5 mm off center")
    dial.add_argument("--locate", action="store_true", help="Locate the shaft center in each frame")
    dial.add_argument("--seed", type=int, default=42)
    dial.add_argument("--serve", action="store_true")
    dial.add_argument("--port", type=int, default=8017)
    from .arm_scene import DESIGNS as SELECTORS

    reach = commands.add_parser(
        "arm-dial", help="Find and turn a passive knob with the complete Taku right arm"
    )
    reach.add_argument("--design", choices=SELECTORS, default="graphite")
    reach.add_argument("--seed", type=int, default=3011)
    reach.add_argument("--start", type=float)
    reach.add_argument("--goal", type=float)
    reach.add_argument("--noise", type=float, default=8.0)
    reach.add_argument("--kick", action="store_true")
    reach.add_argument("--serve", action="store_true")
    reach.add_argument("--port", type=int, default=8018)
    reach.add_argument("--video", type=Path)
    from .instrument_scene import PROFILES as INSTRUMENT_PROFILES

    bench = commands.add_parser(
        "instrument", help="Tune rotary and linear controls and mate a cabled plug"
    )
    bench.add_argument("--sequence", default="dial 82, fader 24, plug in, dial 36")
    bench.add_argument("--profile", choices=INSTRUMENT_PROFILES, default="oxide")
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--stress", action="store_true")
    bench.add_argument("--controller", choices=("local", "openai"), default="local")
    bench.add_argument("--model", default=ASTRA)
    bench.add_argument("--prompt")
    bench.add_argument("--serve", action="store_true")
    bench.add_argument("--port", type=int, default=8015)
    bench.add_argument("--video", type=Path)
    from .hanoi_scene import PROFILES

    hanoi = commands.add_parser("hanoi", help="Rebuild a tower across three stations")
    hanoi.add_argument("--start", default="A", help="A station or an RGB board code")
    hanoi.add_argument("--route", default="C", help="Ordered checkpoints, e.g. 'C B A'")
    hanoi.add_argument("--seed", type=int, default=42)
    hanoi.add_argument("--profile", choices=PROFILES, default="novel")
    hanoi.add_argument("--controller", choices=("local", "openai"), default="local")
    hanoi.add_argument("--model", default=DEFAULT_MODEL)
    hanoi.add_argument("--goal", help="Paid natural language instruction with --controller openai")
    hanoi.add_argument("--serve", action="store_true", help="Launch a local dashboard")
    hanoi.add_argument("--port", type=int, default=8009)
    hanoi.add_argument("--video", type=Path, help="Write an MP4 from a terminal mission")
    commands.add_parser(
        "inspect", help="Print the compiled workcell's joint, site and actuator maps"
    )
    for name in ("demo", "serve", "evaluate"):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--vision",
            action="store_true",
            help="Use RGB + encoders for skills and image-only scene input for OpenAI",
        )
        backend = sub.add_mutually_exclusive_group()
        backend.add_argument("--classical", action="store_true")
        backend.add_argument(
            "--reactive",
            action="store_true",
            help="Dual-camera grasp recovery and RGB destination tracking with occupancy checks",
        )
        backend.add_argument(
            "--adaptive",
            action="store_true",
            help="Dual-camera, goal-conditioned picking with the direct placement policy",
        )
        backend.add_argument(
            "--direct",
            action="store_true",
            help="Learned RGB-to-joint controller with a learned stop output",
        )
        backend.add_argument(
            "--servo", action="store_true", help="Continuous learned RGB control, implies --vision"
        )
        sub.add_argument("--checkpoints", type=Path)
        sub.add_argument(
            "--moving-trays",
            action="store_true",
            help="With --reactive, slide each tray 54 mm on its first placement",
        )
        sub.add_argument("--seed", type=int, default=20000 if name == "evaluate" else 42)
        sub.add_argument("--out", type=Path)
        if name == "demo":
            sub.add_argument("--reverse", action="store_true")
            sub.add_argument("--video", action="store_true")
        if name == "serve":
            sub.add_argument("--port", type=int, default=8000)
            sub.add_argument("--developer", action="store_true")
            sub.add_argument(
                "--controller",
                choices=("manual", "openai", "skydive"),
                default="manual",
                help="Only openai enables paid API missions. Skydive uses the desktop controls.",
            )
            sub.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI Responses model ID")
            sub.add_argument(
                "--max-decisions", type=int, default=12, help="API call limit per goal (1–50)"
            )
        if name == "evaluate":
            sub.add_argument("--count", type=int, default=10)
    sub = commands.add_parser("replay")
    sub.add_argument("folder", type=Path)
    sub.add_argument("--camera", choices=CAMERAS, default="overview")
    sub = commands.add_parser("grade", help="Check recorded visual completion claims offline")
    sub.add_argument("folder", type=Path)
    sub = commands.add_parser("train")
    sub.add_argument("--vision", action="store_true", help="Train RGB + proprioception policies")
    sub.add_argument("--out", type=Path)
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
    if args.command == "arm-dial":
        from .arm_app import run

        run(args)
        return
    if args.command == "rotary":
        from .rotary_app import run

        run(args)
        return
    if args.command == "instrument":
        from .instrument_app import run

        run(args)
        return
    if args.command == "workshop":
        from .workshop_app import run

        run(args)
        return
    if args.command == "hanoi":
        from .hanoi_app import run

        run(args)
        return
    if args.command == "grade":
        from .evaluation import grade_claims

        results = grade_claims(args.folder)
        if not results:
            raise SystemExit("This session has no recorded visual completion claims.")
        print(json.dumps(results, indent=2))
        if not all(item["success"] for item in results):
            raise SystemExit(1)
        return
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
        if args.vision:
            from .visual_training import train_visual as train
        else:
            from .training import train

        for skill in ("pick", "place") if args.skill == "both" else [args.skill]:
            train(
                args.out or Path("runs/trained-vision" if args.vision else "runs/trained"),
                skill,
                args.seed,
                args.generations,
                args.population,
                args.trials,
                args.workers,
            )
        return
    if args.moving_trays and not args.reactive:
        raise SystemExit("--moving-trays needs --reactive")
    if args.classical and args.checkpoints:
        raise SystemExit("--classical cannot load checkpoints")
    checkpoints = None if args.classical else (args.checkpoints or BUNDLED)
    if args.command == "evaluate":
        if args.count < 1:
            raise SystemExit("Choose a positive trial count")
        report = evaluate(
            args.seed,
            args.count,
            checkpoints,
            vision=args.vision,
            servo=args.servo,
            direct=args.direct,
            adaptive=args.adaptive,
            reactive=args.reactive,
            moving_trays=args.moving_trays,
        )
        output = args.out or Path("runs/evaluation.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        for group in ("sorting", "recovery"):
            print(group, sum(t["success"] for t in report[group]), "/", len(report[group]))
        print(output)
        return
    if args.command == "serve":
        from .planner import OpenAIPlanner

        if not 1 <= args.max_decisions <= 50:
            raise SystemExit("Choose --max-decisions from 1 through 50")
        planner = OpenAIPlanner.connect(args.model) if args.controller == "openai" else None
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    folder = args.out or Path("runs") / (stamp + "-" + uuid4().hex[:6])
    recorder = Recorder(folder)
    print("Recording to", folder, flush=True)
    rt = None
    try:
        rt = Runtime(
            args.seed,
            checkpoints,
            recorder=recorder,
            vision=args.vision,
            servo=args.servo,
            direct=args.direct,
            adaptive=args.adaptive,
            reactive=args.reactive,
            moving_trays=args.moving_trays,
        )
        if args.command == "serve":
            from .orchestration import Orchestrator
            from .server import serve

            control = Orchestrator(rt, args.controller, planner, args.max_decisions, args.vision)
            print(
                f"Controller: {args.controller}. Skills: {rt.backend}. "
                f"Dashboard: http://127.0.0.1:{args.port}",
                flush=True,
            )
            serve(rt, args.port, args.developer, control=control)
            return
        result = sort(rt, args.reverse)
        print(json.dumps(result, indent=2))
        for _ in range(50):
            rt.tick()
    finally:
        if rt is not None:
            rt.close()
        recorder.close()
    if args.video:
        print(replay(folder))
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
