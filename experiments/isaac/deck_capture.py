"""Collect overhead color images. Only this offline collector knows the training targets."""

import argparse
from pathlib import Path

import numpy as np
from deck_domain import RES, arrange, camera_noise, overhead, park
from performance_board import build
from rgb_domain import vary
from run import launch

from taku_live.console_performance import KNOBS, SLIDERS, kind
from taku_live.console_scene import Layout
from taku_live.joint_policy import Actor, rz


def capture(app, args):
    from duet import SIGNS
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom
    from sensor import Camera
    from set_design import studio
    from stage import Stage, quat
    from taku import Taku

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base = arrange(Layout(args.seed, "loft"), args.seed, wide=args.wide)
    base.sizes = {}
    stage = Stage(base)
    brain = Actor()
    right, left = Taku(dual=True), Taku(dual=True, side="left")
    stage.robot(right, park(right, brain, args.seed))
    stage.robot(left, park(right, brain, args.seed + 172) * SIGNS, "left_")
    build(stage)
    studio(stage, booth=True, performance=True)
    stage.lights()
    cam = Camera(app, stage, *RES, depth=False)
    cam.look(overhead(args.seed))
    for _ in range(20):
        app.update()
    ops = {}
    for path in [
        "/World/Panel",
        *["/World/Panel/station_" + k for k in base.centers],
        *["/World/" + k for k in stage.bodies],
    ]:
        ops[path] = UsdGeom.Xformable(stage.s.GetPrimAtPath(path)).GetOrderedXformOps()
    scales = {k: stage.bodies[k].AddScaleOp() for k in base.centers}

    def move(path, p, r):
        ops[path][0].Set(Gf.Vec3d(*map(float, p)))
        ops[path][1].Set(quat(r))

    imgs, labels = [], []
    keys = list(base.centers)
    for j in range(args.count):
        seed = args.seed + j
        rng = np.random.default_rng(seed + 912324)
        l = arrange(Layout(seed, "loft"), seed, wide=args.wide)
        lens = overhead(seed)
        if j % 4 == 0:
            vary(stage, rng, "loft")
        targets = []
        with Sdf.ChangeBlock():
            move("/World/Panel", l.origin, l.axes)
            for arm, q, prefix in [
                (right, park(right, brain, seed), ""),
                (left, park(right, brain, seed + 172) * SIGNS, "left_"),
            ]:
                for i, (p, r) in enumerate(arm.forward(q)):
                    move("/World/" + prefix + "link" + str(i), p, r)
            for key, xy in l.centers.items():
                move("/World/Panel/station_" + key, np.r_[xy - base.centers[key], 0.0], np.eye(3))
                category = kind(key)
                knob = category in KNOBS
                slider = category in SLIDERS
                offset = l.initial[key]
                if slider and rng.random() < 0.6:
                    offset = rng.uniform(-0.033, 0.033)
                p = l.origin + l.axes @ np.r_[xy + [0.0, offset], 0.0]
                angle = rng.uniform(-1.12, 1.12) if knob else 0.0
                move("/World/" + key, p + [0.0, 0.0, 0.040 if knob else 0.0], l.axes @ rz(angle))
                scale = rng.choice([0.91, 1.09]) if args.test else rng.uniform(0.93, 1.07)
                scales[key].Set(Gf.Vec3f(scale, scale, 1.0))
                top = p + [0.0, 0.0, 0.059 if knob else 0.057 if slider else 0.042]
                v = lens.rotation.T @ (top - lens.origin)
                pixel = np.array(RES) / 2 + v[:2] * [1, -1] * RES[1] / (-2 * v[2] * lens.tangent)
                targets.append(np.r_[pixel, p, offset, np.arctan2(l.axes[1, 0], l.axes[0, 0])])
        cam.read(lens, frames=1)
        rgb, _ = cam.read(lens, frames=3)
        image = camera_noise(rgb, rng)
        if j in (0, 1, 5) or j % 250 == 0:
            Image.fromarray(image).save(out / f"{seed}.jpg", quality=96)
        imgs.append(image)
        labels.append(targets)
        if len(imgs) >= 40 or j == args.count - 1:
            dest = out / f"{seed}.npz"
            tmp = dest.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, images=np.stack(imgs), targets=np.array(labels, dtype="f"), keys=keys)
            tmp.replace(dest)
            print("CAPTURE", seed, j + 1, flush=True)
            imgs, labels = [], []


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--wide", action="store_true", help="Collect the paired-filter layout")
    args = parser.parse_args()
    app = launch()
    try:
        capture(app, args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
