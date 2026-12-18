"""Two-deck RTX edit, either per pose or on a continuous audio clock."""

import argparse
import json
from pathlib import Path

import numpy as np
from film import shot
from run import launch

from taku_live.console_mix import assess
from taku_live.console_performance import kind
from taku_live.console_score import load_take
from taku_live.joint_vision import Lens

INTRO = 90
OUTRO = 180


def sequence(ep):
    frames = ep["frames"]
    shots = [("wide", i / INTRO * 0.8, 0) for i in range(INTRO)]
    for seg, m in enumerate(ep["performance"]["moves"]):
        idx = [i for i, f in enumerate(frames) if f["segment"] == seg]
        k = m["control"]
        cut = next((i for i in idx if frames[i]["skill"] == "grasp"), idx[-1]) - 10
        if k == "wait":
            cut = idx[-1]
        for i in idx:
            if i < cut or k == "wait":
                name = "full" if seg % 2 else "wide"
                progress = (i - idx[0]) / max(1, cut - idx[0])
            else:
                name = k
                progress = (i - cut) / max(1, idx[-1] - cut)
            if ep.get("dual"):
                frame = frames[i]
                progress = (i - idx[0]) / max(1, idx[-1] - idx[0])
                if k == "cross":
                    name = "pair" if frame.get("both") else "full"
                    if seg in (2, 3) and frame.get("both") and frame["skill"] in ("reach", "clear"):
                        name = "portrait"
                elif k.startswith("pitch") and frame.get("task") == "jog" + k[-1]:
                    name = "jog" + k[-1]
                elif name == "wide":
                    name = "portrait"
            shots.append((name, progress, i))
    return shots + [("full", i / OUTRO, len(frames) - 1) for i in range(OUTRO)]


def lens_for(l, name, u):
    from stage import look

    if name == "wide":
        return shot(l, "wide", u)
    t = u - 0.5
    if name == "arc":
        eye = np.array([1.58 * np.cos(t), 1.58 * np.sin(t), 1.46 + 0.24 * t])
        focus = np.array([0.105, 0, 1.04])
        height = 1.27 + 0.12 * t
    elif name == "desk":
        eye = l.origin + [0.79 - 0.16 * t, -0.78 * t, 0.61 + 0.19 * t]
        focus = l.origin + [0.014, 0, 0.072]
        height = 0.65 - 0.09 * t
    elif name == "portrait":
        eye = np.array([1.45 - 0.18 * t, -0.31 + 0.40 * t, 1.32])
        focus = np.array([0.10, 0.0, 1.034])
        height = 1.19
    elif name == "filters":
        eye = l.origin + [0.46 - t * 0.06, 0.12 * t, 0.335 + 0.06 * t]
        focus = l.origin + [-0.005, 0.0, 0.087]
        height = 0.256
    elif name == "pair":
        eye = np.array([0.837 - t * 0.16, 0.018 + 0.30 * t, 1.31 + t * 0.14])
        focus = l.origin + [-0.010, 0.032, -0.008]
        height = 0.434
    elif name == "full":
        eye = np.array([0.84, l.origin[1] + 0.27 * t, 1.56 + t * 0.09])
        focus = l.origin + [0.036, 0, 0.057]
        height = 0.50 + 0.07 * u
    else:
        x, y = l.centers[name]
        focus = l.origin + l.axes @ [x, y, 0.046]
        k = kind(name)
        direction = -1 if y > 0 else 1
        if k == "jog":
            eye = focus + [0.369, direction * (0.19 + 0.17 * t), 0.342 + 0.10 * t]
            height = 0.222
        elif k in ("pitch", "cross"):
            eye = focus + [0.426, 0.128 * t, 0.24 - 0.04 * t]
            height = 0.201
        else:
            eye = focus + [0.39, direction * (0.135 + 0.16 * t), 0.237]
            height = 0.176
    return Lens(eye, look(eye, focus), height / (2 * np.linalg.norm(eye - focus)))


def render(app, args):
    from performance_board import build, position
    from PIL import Image
    from pxr import Gf, UsdGeom
    from rgb_rig import decorate
    from sensor import Camera
    from set_design import studio
    from stage import Stage, quat
    from taku import Taku

    from taku_live.console_scene import Layout

    ep = load_take(args.input)
    if not assess(ep)["passed"]:
        raise ValueError("Incomplete set")
    dual = ep.get("dual", False)
    l = position(Layout(ep["seed"], ep["style"]), ep["seed"], dual)
    if ep.get("sensory"):
        from deck_domain import arrange

        arrange(l, ep["seed"], wide=ep.get("wide_deck", False))
    stage = Stage(l)
    arm = Taku(dual=dual)
    stage.robot(arm, np.array(ep["frames"][0]["q"]))
    if dual:
        stage.robot(
            Taku(side="left", dual=True), np.array(ep["frames"][1]["joints"]["left"][0]), "left_"
        )
    build(stage)
    studio(stage, booth=True, performance=True)
    stage.lights()
    decorate(stage, ep["seed"], booth=True)
    if args.replay:
        from replay import export

        export(
            stage, ep["frames"], args.out, lens_for(l, "full", 0.5), args.tracks, ep["performance"]
        )
        return
    cam = Camera(app, stage, args.width, args.width * 9 // 16, depth=False)
    cam.look(lens_for(l, "wide", 0))
    for _ in range(18):
        app.update()
    ops = {k: UsdGeom.Xformable(node).GetOrderedXformOps() for k, node in stage.bodies.items()}
    timeline = args.timeline is not None
    if timeline:
        from film_motion import camera_clock, default_cuts, pose_clock, read_rows, resample

        positions = pose_clock(ep["frames"], read_rows(args.timeline), args.fps)
        parts = resample(ep["frames"], positions)
        cuts = (
            json.loads(args.cuts.read_text())
            if args.cuts
            else default_cuts(ep["frames"], positions, args.fps)
        )
        shots = [
            (name, u, float(positions[i]))
            for i, (name, u) in enumerate(camera_clock(cuts, len(positions), args.fps))
        ]
    else:
        shots = sequence(ep)
    metadata = args.out / "clock.json"
    if metadata.exists():
        raise ValueError("Choose a fresh output folder for a new render")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "shots.json").write_text(json.dumps(shots))
    prev = None
    order = range(len(shots))
    if args.scout:
        order = sorted({round(t * args.fps) for t in args.scout})
        if order[0] < 0 or order[-1] >= len(shots):
            raise ValueError("Preview time is outside the recording")
    track_arms = timeline and ep.get("wide_deck") and not args.scout
    if track_arms:
        from arm_clearance import LINKS

        rendered = []
    for i in order:
        name, u, idx = shots[i]
        if timeline:
            poses = ((k, (p[i], r[i])) for k, (p, r) in parts.items())
        else:
            poses = ep["frames"][idx]["poses"].items()
        for k, (p, r) in poses:
            ops[k][0].Set(Gf.Vec3d(*p))
            ops[k][1].Set(quat(np.asarray(r)))
        rgb, _ = cam.read(lens_for(l, name, u), 2 if prev == name and not args.scout else 8)
        if track_arms:
            rendered.append(
                [np.asarray(stage.bodies[k].ComputeLocalToWorldTransform(0)) for k in LINKS]
            )
        Image.fromarray(rgb).save(args.out / f"{i:04d}.jpg", quality=97, subsampling=0)
        if i % 40 == 0:
            print("FILM", i, len(shots), name, idx, flush=True)
        prev = name
    if track_arms:
        np.save(args.out / "rendered-arms.npy", np.asarray(rendered))
    if timeline and not args.scout:
        metadata.write_text(json.dumps({"fps": args.fps, "frames": len(shots)}))
    print("EXPORTED", len(order))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--timeline", type=Path, help="Live recording directory with timeline")
    parser.add_argument("--cuts", type=Path, help="JSON camera path on the audio clock")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--scout", type=float, nargs="+", help="Preview selected seconds only")
    parser.add_argument("--tracks", type=Path, nargs=2)
    args = parser.parse_args()
    if args.timeline and args.replay:
        parser.error("Choose either --timeline for an RTX film or --replay for a scene export")
    if (args.scout or args.cuts) and not args.timeline:
        parser.error("--scout and --cuts need a timeline")
    app = launch(args.samples)
    try:
        render(app, args)
    finally:
        app.close()
