"""Run one continuous Isaac Sim episode and capture every rigid pose at 30 Hz."""

import argparse
import json
import os
from pathlib import Path


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=36)
    parser.add_argument(
        "--style",
        choices=("studio", "night", "field", "prototype", "loft", "gallery"),
        default="studio",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/isaac"))
    parser.add_argument("--angle", type=float, default=22.0)
    parser.add_argument("--level", type=float, default=78.0)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--tracks", type=Path, nargs=2, help="Pair of synchronized 48 kHz PCM16 wave loops"
    )
    parser.add_argument(
        "--booth", action="store_true", help="Twin DJ decks and physics-driven stereo mix"
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=("patch", "level", "dial", "key"),
        default=["patch", "level", "dial", "key"],
    )
    parser.add_argument("--plan", type=Path)
    parser.add_argument(
        "--program", type=Path, help="Direct control baseline using a bounded Astra motion program"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--rgb", action="store_true", default=True, help="Learned RGB policy (default)"
    )
    mode.add_argument(
        "--depth", dest="rgb", action="store_false", help="Reproduce the earlier depth baseline"
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--recover-obstruction",
        action="store_true",
        help="Allow one lift and reacquisition after early finger contact",
    )
    parser.add_argument(
        "--profile",
        choices=("film", "guarded", "adaptive"),
        default="adaptive",
        help="RGB stopping rules and withdrawal margin",
    )
    parser.add_argument(
        "--receipt", type=Path, help="Attach a matching planner record for the film"
    )
    args = parser.parse_args()
    if not args.rgb and args.recover_obstruction:
        parser.error("Obstruction recovery requires the RGB controller")
    from dex.console_plan import validate, validate_receipt

    plan = validate(
        json.loads(args.plan.read_text())
        if args.plan
        else {"tasks": args.tasks, "level": args.level, "angle": args.angle}
    )
    args.tasks, args.level, args.angle = plan["tasks"], plan["level"], plan["angle"]
    args.planner = None
    if args.receipt:
        if not args.plan:
            parser.error("Pass a plan with its receipt")
        args.planner = json.loads(args.receipt.read_text())
        validate_receipt(args.planner, plan)
    if args.booth and not args.rgb:
        parser.error("The booth requires RGB")
    args.direct = None
    if args.program:
        if not args.rgb or not args.planner:
            parser.error("Comparison requires RGB, a matching task plan and receipt")
        from code_policy import parse

        args.direct = json.loads(args.program.read_text())
        if args.direct["status"] != "completed" or any(
            args.direct[k] != args.planner[k] for k in ("instruction", "image_sha256", "model")
        ):
            parser.error("The direct and hierarchical requests must match")
        args.code = parse(args.direct["program"], args.tasks)
    return args


def launch(samples=0):
    from isaacsim import SimulationApp

    # On shared GPU hosts the visible CPU count can exceed the container quota.
    threads = int(os.getenv("DEX_ISAAC_THREADS", "12"))
    if not 1 <= threads <= 64:
        raise ValueError("Choose 1 to 64 Isaac threads")
    limits = {}
    physics = []
    if "DEX_ISAAC_THREADS" in os.environ:
        limits["limit_cpu_threads"] = threads
        physics.append(f"--/persistent/physics/numThreads={min(2, threads)}")
    return SimulationApp(
        {
            **limits,
            "headless": True,
            "renderer": "PathTracing" if samples else "RayTracedLighting",
            "samples_per_pixel_per_frame": max(1, samples),
            "denoiser": True,
            "width": 640,
            "height": 360,
            "multi_gpu": False,
            "extra_args": [
                "--allow-root",
                "--/rtx/verifyDriverVersion/enabled=false",
                f"--/plugins/carb.tasking.plugin/threadCount={threads}",
                *physics,
                "--/persistent/physics/updateToUsd=true",
                "--/crashreporter/enabled=false",
            ],
        }
    )


def execute(app, args):
    import numpy as np
    import omni.physx
    from desk import desk
    from PIL import Image
    from set_design import studio
    from stage import Stage, pose
    from taku import OPEN, Taku

    from dex.console_scene import Layout
    from dex.console_score import grade
    from dex.joint_policy import Actor

    args.out.mkdir(parents=True, exist_ok=True)
    from duet import SIGNS, Duet, angles, start

    live = getattr(args, "live", None)
    dual = live is not None
    sensory = dual and getattr(live, "sensory", False)
    duet = None
    arm = Taku(dual=dual)
    arms = {"right": arm}
    brain = Actor()
    layout = Layout(args.seed, args.style)
    if args.rgb:
        from dex.console_scene import domain

        domain(layout, args.seed)
    elif args.style in ("loft", "gallery"):
        raise ValueError("These scenes require --rgb")
    performance = getattr(args, "performance", None)
    if performance:
        from performance_board import build, position

        if sensory:
            from deck_domain import arrange, park

            arrange(layout, args.seed, wide=getattr(live, "bass_swap", False))
        else:
            position(layout, args.seed, dual)
    reset = park if sensory else start
    q = reset(arm, brain, args.seed) if dual else arm.reset(args.seed, brain.starts, layout.origin)
    stage = Stage(layout)
    stage.robot(arm, q)
    if dual:
        arms["left"] = Taku(side="left", dual=True)
        left_q = reset(arm, brain, args.seed + 172) * SIGNS
        stage.robot(arms["left"], left_q, "left_")
    if performance:
        build(stage)
    else:
        desk(stage)
    studio(stage, booth=args.booth, performance=bool(performance))
    stage.lights()
    if args.rgb:
        from rgb_rig import Rig, decorate

        decorate(stage, args.seed, booth=args.booth)
        if sensory:
            from deck_domain import RES, camera_noise, overhead
            from sensor import Camera

            lens = overhead(args.seed)
            overview = Camera(app, stage, *RES, depth=False, path="/World/Overview")
            overview.look(lens)
            for _ in range(18):
                app.update()
            overview.read(lens, frames=3)
            pixels, _ = overview.read(lens, frames=4)
            overview_rgb = camera_noise(pixels, np.random.default_rng(7 + args.seed))
            if getattr(args, "ablation", None) == "blank":
                overview_rgb.fill(0)
            if getattr(args, "ablation", None) == "dark_noise":
                noise = np.random.default_rng(args.seed + 574).normal(0, 16, overview_rgb.shape)
                overview_rgb = np.clip(overview_rgb * 0.48 + noise, 0, 255).astype("uint8")
            Image.fromarray(overview_rgb).save(args.out / "overview.png")
            overview.rgb.detach([overview.rp])
            overview.rp.destroy()
        rig = Rig(app, stage, arm, args.seed, args.out)
        if performance:
            from dex.joint_vision import Lens

            lens = rig.survey
            scale = 1.46
            if dual:
                from performance_film import lens_for

                lens = lens_for(layout, "full", 0.5)
                scale = 1.38
            rig.survey = Lens(lens.origin, lens.rotation, lens.tangent * scale)
        for _ in range(16):
            app.update()
        survey = rig("survey", q)
        Image.fromarray(survey).save(args.out / "survey.jpg", quality=96)
    else:
        from sensor import Camera

        from dex.console_vision import measure_handle

        cam = Camera(app, stage, 512, 512)
        cam.look(layout.lenses[0])
        for _ in range(18):
            app.update()
        print("SCENE", args.seed, layout.initial, "start", arm.pose(q)[0])
        for i, lens in enumerate(layout.lenses):
            rgb, depth = cam.read(lens)
            Image.fromarray(rgb).save(args.out / f"view{i}.jpg", quality=95)
            for k in layout.initial:
                try:
                    f, n = measure_handle(depth, lens, layout.origin, layout.axes, k)
                    print(
                        "VIEW",
                        i,
                        k,
                        ((f.top - layout.origin) @ layout.axes * 1000).round(2),
                        round(f.radius * 1000, 2),
                        n,
                    )
                except ValueError as e:
                    print("VIEW", i, k, str(e))
    if args.preview:
        return
    from pxr import UsdUtils

    sim = omni.physx.get_physx_simulation_interface()
    sim.attach_stage(UsdUtils.StageCache.Get().GetId(stage.s).ToLongInt())
    record = []
    reactive = dual and live.reactive
    substeps = 6 if reactive else 16
    if reactive:
        from pxr import Sdf

        rig.fast = True
    dt = 1 / (30 * substeps)
    time = 0.0
    target = np.r_[np.rad2deg(q), -OPEN, OPEN]

    if dual:
        target = np.r_[target, np.rad2deg(left_q), -OPEN, OPEN]
    readings = {}
    trace = []
    guarded = sensory and getattr(live, "bass_swap", False)
    if guarded:
        from arm_clearance import LINKS, Clearance

        clearance = Clearance(arms)
        links = [stage.bodies[name] for name in LINKS]

    def read(side):
        data = {k: pose(v) for k, v in stage.bodies.items()}
        for name, model in arms.items():
            readings[name] = angles(model, data)
        return *readings[side], data

    from time import perf_counter

    active_start = None

    segment = 0

    def step(goal, gap, task, skill):
        nonlocal target, time
        side = duet.side if duet else "right"
        end = target.copy()
        offset = 9 if side == "left" else 0
        end[offset : offset + 9] = np.r_[np.rad2deg(goal), -gap, gap]
        if duet and duet.assisting:
            other = 9 - offset
            end[other : other + 9] = duet.accompany()
        if guarded:
            command_gap = clearance.check_target(end)
        if reactive:
            moving = np.flatnonzero(end != target)
        for j in range(1, substeps + 1):
            values = target + (end - target) * j / substeps
            if reactive:
                with Sdf.ChangeBlock():
                    for i in moving:
                        stage.targets[i].Set(float(values[i]))
            else:
                for attr, v in zip(stage.targets, values):
                    attr.Set(float(v))
            sim.simulate(dt, time)
            sim.fetch_results()
            if guarded:
                trace.append([np.asarray(node.ComputeLocalToWorldTransform(0)) for node in links])
            time += dt
        target = end
        enc, aperture, data = read(side)
        # Instrument transducers feed the sound engine and the offline evaluator.
        score = {}
        for name, (x, y) in layout.centers.items():
            p, r = data[name]
            local = layout.axes.T @ (p - layout.origin) - [x, y, 0]
            u = layout.axes.T @ r[:, 0]
            if performance:
                from dex.console_performance import KNOBS, SLIDERS, kind

                k = kind(name)
                score[name] = float(
                    np.arctan2(u[1], u[0]) if k in KNOBS else local[1 if k in SLIDERS else 2]
                )
                continue
            score[name] = float(
                np.arctan2(u[1], u[0]) if name == "dial" else local[2 if name == "key" else 1]
            )
        record.append(
            {
                "task": task,
                **({"command_clearance": command_gap} if guarded else {}),
                **(duet.update(readings) if duet else {}),
                **({"segment": segment} if performance else {}),
                "elapsed": perf_counter() - active_start if active_start is not None else 0.0,
                "rgb": rig.index if args.rgb else None,
                "skill": skill,
                "score": score,
                "gap": aperture,
                "q": enc.tolist(),
                "command": goal.tolist(),
                "poses": {k: [p.tolist(), r.tolist()] for k, (p, r) in data.items()},
            }
        )
        if live is not None:
            live.observe(record[-1], rig, segment)
        if len(record) == 1 or record[-2]["skill"] != skill or len(record) % 12 == 0:
            if performance:
                print(
                    "DECK",
                    len(record),
                    segment,
                    task,
                    skill,
                    arms[side].pose(enc)[0].round(4),
                    round(aperture * 1000, 2),
                    round(score.get(task, 0), 5),
                )
                return enc, aperture
            print(
                "STEP",
                len(record),
                task,
                skill,
                "hand",
                arm.pose(enc)[0].round(4),
                "gap",
                round(aperture * 1000, 1),
                "plant",
                np.round(
                    [
                        score["patch"] * 1000,
                        score["level"] * 1000,
                        np.degrees(score["dial"]),
                        score["key"] * 1000,
                    ],
                    2,
                ),
            )
        return enc, aperture

    try:
        enc, gap = step(q, OPEN, args.tasks[0], "locate")
        print("RESET ERROR", enc - q)
        if args.direct:
            from code_policy import drive

            active_start = perf_counter()
            drive(arm, enc, gap, step, args.code)
            return
        if args.rgb:
            from rgb_control import RGBController
            from rgb_net import ROOT, Vision

            vision = Vision(args.weights or ROOT, ensemble=args.profile == "adaptive")
            if performance:
                import torch

                net = ROOT.with_name("performance") / "hand.pt"
                if not net.is_file():
                    raise FileNotFoundError("The performance wrist checkpoint is required")
                vision.nets["hand"].load_state_dict(
                    torch.load(net, map_location="cpu", weights_only=True)
                )
                if sensory:
                    vision.nets["turn"].load_state_dict(
                        torch.load(net.with_name("turn.pt"), map_location="cpu", weights_only=True)
                    )
                print("Wrist encoder", net.name, flush=True)
            controller = RGBController
            if performance:
                from performance_arm import DeckArm

                controller = DeckArm
            policy = controller(
                arm,
                brain,
                vision,
                rig,
                step,
                enc,
                gap,
                args.angle,
                args.level,
                args.profile,
            )
            policy.can_retry = args.recover_obstruction
            policy.fuse_rail = args.recover_obstruction
        else:
            from control import Controller

            policy = Controller(
                arm, brain, layout.origin, layout.axes, layout.lenses, cam, step, enc, gap, args
            )
        active_start = perf_counter()
        if performance:
            policy.configure(performance)
            if live is None:
                for segment, item in enumerate(performance["moves"]):
                    policy.play(item)
            else:
                if sensory:
                    from deck_control import SurveyDuet
                    from deck_net import Survey

                    observation = Survey(wide=guarded)(overview_rgb)
                    duet = SurveyDuet(live, arms, brain, vision, rig, step, readings, observation)
                else:
                    duet = Duet(live, arms, brain, vision, rig, step, readings, performance)
                performance["moves"].clear()
                args.tasks.clear()
                live.ready(survey)
                for segment, item in enumerate(live.moves()):
                    performance["moves"].append(item)
                    args.tasks.append(item["control"])
                    duet.play(item)
                    live.complete(performance, record)
        else:
            for task in args.tasks:
                policy.perform(task)
    finally:
        if record and (not live or live.started):
            result = {
                **({"dual": True} if dual else {}),
                **({"sensory": True} if sensory else {}),
                **({"bass_swap": True} if getattr(live, "bass_swap", False) else {}),
                "execution_seconds": perf_counter() - active_start if active_start else None,
                "seed": args.seed,
                "style": args.style,
                "angle": args.angle,
                "level": args.level,
                "tasks": args.tasks,
                "rgb": args.rgb,
                "booth": args.booth,
                "profile": args.profile if args.rgb else "depth",
                "recover_obstruction": args.rgb and args.recover_obstruction,
                "planner": None if args.direct else args.planner,
                "direct": args.direct,
                "frames": record,
                "initial": layout.initial,
            }
            if performance:
                result["performance"] = performance
            if guarded:
                result["wide_deck"] = True
                result["physics_substeps"] = substeps
                np.save(args.out / "arm-transforms.npy", np.asarray(trace))
            (args.out / "episode.json").write_text(json.dumps(result))
            if performance:
                if live is not None:
                    from dex.console_mix import assess

                    summary = assess(result)
                else:
                    from performance_audio import evaluate

                    summary = evaluate(result, args.out, args.tracks)
            else:
                summary = grade(result)
            (args.out / "score.json").write_text(json.dumps(summary, indent=2))
            print("RESULT", summary)
        sim.detach_stage()
        if sensory:
            rig.camera.rgb.detach([rig.camera.rp])
            rig.camera.rp.destroy()
        if record and args.booth and not performance:
            from music import mix

            mix(args.out / "mix.wav", record + record[-1:] * 150, 30, args.tracks)


if __name__ == "__main__":
    args = options()
    app = launch()
    try:
        execute(app, args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
