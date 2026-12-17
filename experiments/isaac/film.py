"""Render only recorded Isaac Sim poses. Each output frame indexes one measured sample."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from run import launch

from taku_live.console_scene import Layout
from taku_live.console_score import grade, load_take
from taku_live.joint_vision import Lens


def shot(layout, kind, t):
    from stage import look

    pan = t - 0.5
    if kind == "wide":
        eye = np.array([1.41 - 0.15 * pan, -1.08 + 0.29 * pan, 1.35 - 0.09 * pan])
        focus = np.array([0.095, -0.121, 1.035])
        height = 1.29 - 0.12 * pan
    elif kind == "control":
        eye = np.array([0.987, -0.42, 1.265])
        focus = layout.origin + [0.018, 0, 0.084]
        height = 0.515
    elif kind == "mix":
        eye = np.array([0.97, -0.208 + 0.195 * pan, 1.64 - 0.10 * pan])
        focus = np.array([0.31, -0.204, 0.721])
        height = 0.825 - 0.055 * pan
    elif kind == "desk":
        eye = np.array([0.94, -0.57 + 0.18 * pan, 1.39])
        focus = layout.origin + [0, 0, 0.087]
        height = 0.51 - 0.045 * pan
    else:
        target = layout.origin + layout.axes @ np.r_[layout.centers[kind], 0.061]
        offset, height = {
            "patch": ([0.57, -0.14 + 0.14 * pan, 0.225], 0.242),
            "level": ([0.43, 0.10 - 0.12 * pan, 0.165], 0.225),
            "dial": ([0.47, 0.31 + 0.27 * pan, 0.225], 0.192),
            "key": ([0.45, -0.14 + 0.15 * pan, 0.18], 0.169),
        }[kind]
        eye = target + offset
        focus = target
    return Lens(eye, look(eye, focus), height / (2 * np.linalg.norm(eye - focus)))


def render(app, args):
    from desk import desk
    from PIL import Image
    from pxr import Gf, UsdGeom
    from sensor import Camera
    from set_design import studio
    from stage import Stage, quat
    from taku import Taku

    episode = load_take(args.input)
    frames = episode["frames"]
    passed = grade(episode)["passed"]
    if not (args.scout or args.comparison) and not passed:
        raise ValueError("Cannot export an incomplete run as a successful episode")
    layout = Layout(episode["seed"], episode["style"])
    if episode.get("rgb"):
        from taku_live.console_scene import domain

        domain(layout, episode["seed"])
    stage = Stage(layout)
    arm = Taku()
    stage.robot(arm, np.array(frames[0]["q"]))
    desk(stage)
    booth = episode.get("booth", False)
    studio(stage, booth=booth)
    stage.lights()
    if episode.get("rgb"):
        from rgb_rig import decorate

        decorate(stage, episode["seed"], booth=booth)
    if args.replay:
        if not booth:
            raise ValueError("Replay export requires a booth recording")
        from replay import export

        export(stage, frames, args.out, shot(layout, "wide", 0.4), args.tracks)
        return
    camera = Camera(app, stage, args.width, args.width * 9 // 16, depth=False)
    camera.look(shot(layout, "wide", 0))
    for _ in range(24):
        app.update()
    ops = {k: UsdGeom.Xformable(node).GetOrderedXformOps() for k, node in stage.bodies.items()}
    scenes = []
    for task in episode["tasks"]:
        indices = [i for i, f in enumerate(frames) if f["task"] == task]
        if not indices:
            continue
        seen = [i for i in indices if frames[i]["skill"] not in ("locate", "reach")]
        cut = (min(seen) if seen else indices[-1]) - 10
        for i in indices:
            if i < cut:
                name = "wide" if task in ("patch", "dial") else "desk"
                progress = (i - indices[0]) / max(1, cut - indices[0])
            else:
                name = task
                progress = (i - cut) / max(1, indices[-1] - cut)
            scenes.append((name, progress, i))
    if args.comparison:
        # Include misses in the benchmark. Keep the camera identical.
        scenes = [("control", 0.5, i) for i in range(len(frames))]
    elif args.scout:
        scenes = [("wide", 0.5, 0), ("desk", 0.5, 0)]
        if booth:
            scenes.append(("mix", 0.5, 0))
        for task in episode["tasks"]:
            indices = [
                i
                for i, f in enumerate(frames)
                if f["task"] == task and f["skill"] in ("insert", "slide", "rotate", "press")
            ]
            scenes.append((task, 0.5, indices[len(indices) // 2] if indices else 0))
    else:
        intro = 84 if episode.get("rgb") else 40
        if booth:
            scenes = [("mix" if name == "desk" else name, t, idx) for name, t, idx in scenes]
        scenes = (
            [("wide", i / (1.5 * intro), 0) for i in range(-intro, 0)]
            + scenes
            + (
                [("mix", i / 110, len(frames) - 1) for i in range(110)]
                if booth
                else [("desk", i / 45, len(frames) - 1) for i in range(45)]
            )
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "shots.json").write_text(json.dumps(scenes))
    prev = None
    start = time.monotonic()
    for i, (name, progress, idx) in enumerate(scenes):
        dest = args.out / (name + ".jpg" if args.scout else f"{i:04d}.jpg")
        if args.resume and dest.exists():
            continue
        for k, (p, r) in frames[idx]["poses"].items():
            ops[k][0].Set(Gf.Vec3d(*p))
            ops[k][1].Set(quat(np.asarray(r)))
        if booth:
            for op, rate in zip(stage.platters, [33.333, 45.0]):
                op.Set(float(-rate * 6 * i / 24))
        lens = shot(layout, name, progress)
        count = args.settle if prev == name else max(9, args.settle)
        rgb, _ = camera.read(lens, count)
        picture = Image.fromarray(rgb)
        if args.comparison and not passed:
            from PIL import ImageDraw

            ImageDraw.Draw(picture).text((12, 12), "INCOMPLETE TRIAL", fill="white")
        picture.save(dest, quality=97, subsampling=0)
        prev = name
        if args.scout or i % 20 == 0:
            print("FILM", i, len(scenes), name, idx, round(time.monotonic() - start, 2), flush=True)
    print("EXPORTED", len(scenes), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("runs/isaac"))
    parser.add_argument("--out", type=Path, default=Path("runs/film"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--settle", type=int, default=4)
    parser.add_argument("--scout", action="store_true")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Write animated booth.usdc with an attached stereo mix",
    )
    parser.add_argument("--tracks", type=Path, nargs=2)
    parser.add_argument(
        "--comparison",
        action="store_true",
        help="Fixed view of every measured pose, including failed attempts",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    app = launch(args.samples)
    try:
        render(app, args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
