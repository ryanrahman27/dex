"""Isaac RTX training pairs. Privileged poses are labels and never enter the inference API."""

import argparse
import time
from pathlib import Path

import numpy as np
from rgb_domain import TASKS, TRAIN, mount, survey, vary
from run import launch

from taku_live.console_scene import FINISHES, Layout, domain
from taku_live.joint_policy import Actor, rz
from taku_live.joint_vision import Lens, frame


def collect(app, args):
    from desk import desk
    from PIL import Image
    from pxr import Gf, UsdGeom
    from sensor import Camera
    from set_design import studio
    from stage import Stage, quat
    from taku import TIP, Taku

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    layout = Layout(args.seed, args.style)
    arm = Taku()
    actor = Actor()
    stage = Stage(layout)
    stage.robot(arm, actor.starts[0])
    desk(stage)
    studio(stage)
    stage.lights()
    cam = Camera(app, stage, 160, 160, depth=False)
    rng = np.random.default_rng(args.seed)
    cam.look(survey(rng))
    ops = {k: UsdGeom.Xformable(n).GetOrderedXformOps() for k, n in stage.bodies.items()}
    ops["panel"] = UsdGeom.Xformable(stage.s.GetPrimAtPath("/World/Panel")).GetOrderedXformOps()
    scales = {k: stage.bodies[k].AddScaleOp() for k in TASKS}
    for _ in range(14):
        app.update()

    def pose(k, p, r):
        ops[k][0].Set(Gf.Vec3d(*p.tolist()))
        ops[k][1].Set(quat(r))

    def capture(lens):
        if args.refresh:
            cam.read(lens, frames=2)
        rgb, _ = cam.read(lens, frames=args.frames)
        return rgb.copy()

    start = time.monotonic()
    base = {k: v.copy() for k, v in layout.centers.items()}
    rd, wp, wf, *_ = FINISHES[args.style]
    samples = []
    for i in range(args.count):
        task = (
            ("level" if i % 5 < 3 else "dial" if i % 5 == 3 else "key")
            if args.fine
            else TASKS[i % 4]
        )
        if args.rail:
            task = "level"
        layout.centers = {k: v.copy() for k, v in base.items()}
        domain(layout, int(rng.integers(8000000)))
        if i % 8 == 0:
            vary(stage, rng, args.style)
        if i % 4 == 0:
            q = actor.starts[rng.integers(len(actor.starts))]
            for j, (p, r) in enumerate(arm.forward(q)):
                pose(f"link{j}", p, r)
        layout.centers["dial"] += rng.uniform(-0.006, 0.006, 2)
        layout.centers["key"] += rng.uniform(-0.006, 0.006, 2)
        shift = rng.uniform(-0.033, 0.033)
        angle = rng.uniform(-1.49, 1.49)
        origin, axes = layout.origin, layout.axes
        pose("panel", origin, axes)
        points = []
        for k, rad in zip(TASKS, [wp, wf, rd, 0.025]):
            x, y = layout.centers[k]
            if k == "level":
                y += shift
            if k == "patch":
                y += rng.uniform(-0.024, -0.014)
            pos = origin + axes @ [x, y, 0.04 if k == "dial" else 0.0]
            pose(k, pos, axes @ rz(angle) if k == "dial" else axes)
            size = rng.uniform(0.88, 1.075)
            scales[k].Set(
                Gf.Vec3f(
                    float(size if k in ("dial", "key") else rng.uniform(0.8, 1.16)),
                    float(size),
                    1.0,
                )
            )
            # Teacher tool center at closure, or above the key with the fingers closed.
            g = origin + axes @ [x, y, 0.050 if k == "key" else 0.025]
            if k == task:
                target = g
                width = rad * size
            points.append(g)
        wide = i % 5 == 0 and not args.fine and not args.rail
        if wide:
            for j, (p, r) in enumerate(arm.forward(actor.starts[rng.integers(len(actor.starts))])):
                pose(f"link{j}", p, r)
            rgb = capture(survey(rng))
            label = np.array(points).flatten()
        else:
            tight = rng.random() < 0.46
            err = rng.normal(0, 0.0027 if tight else 0.012, 2).clip(-0.032, 0.032)
            h = rng.uniform(-0.003, 0.009) if tight else rng.uniform(0.006, 0.076)
            if args.fine:
                tight = task != "level"
                h = rng.uniform(0.026, 0.063) if task == "level" else rng.uniform(-0.004, 0.008)
                err = rng.normal(0, 0.005 if task == "level" else 0.002, 2)
            if args.rail:
                tight = False
                h = rng.uniform(0.023, 0.058)
                err = rng.normal(0, 0.0055, 2)
            yaw = rng.uniform(-1.5, 1.5) if task == "dial" and tight else rng.uniform(-0.13, 0.13)
            if args.rail:
                yaw = rng.uniform(-0.024, 0.024)
            r = frame(np.r_[rng.uniform(-0.038, 0.038, 2), 1]) @ rz(yaw)
            p = target + np.r_[err, h]
            gap = (
                max(0.011, width - 0.0005)
                if tight and rng.random() < 0.44 and task != "key"
                else 0.034
            )
            if task == "key" and tight and rng.random() < 0.4:
                gap = 0.004
            wrist = p - r @ TIP
            pose("link6", wrist, r)
            for j, sign in ((7, -1), (8, 1)):
                pose(f"link{j}", wrist + r @ (arm.offsets[j] + np.array([0, gap * sign, 0])), r)
            lens = mount(rng)
            rgb = capture(Lens(p + r @ lens.origin, r @ lens.rotation, lens.tangent))
            rot = r.T @ axes
            local = rot @ rz(angle)
            label = np.r_[
                r.T @ (target - p), width, shift, local[:2, 0], rot[1, 0], rot[:2, 2], gap, h
            ]
        if i < 20:
            Image.fromarray(rgb).save(out / f"{args.style}-{i}.jpg", quality=95)
        samples.append((rgb, label, -1 if wide else TASKS.index(task)))
        if len(samples) == 200 or i == args.count - 1:
            rgb, y, id_ = map(np.stack, zip(*samples))
            path = out / f"{args.style}-{args.seed}-{i:06d}.npz"
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, rgb=rgb, y=y, task=id_)
            tmp.replace(path)
            samples = []
            print("CAPTURE", args.style, i + 1, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rail", action="store_true")
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--style", choices=TRAIN, default="studio")
    parser.add_argument("--seed", type=int, default=3812)
    parser.add_argument("--count", type=int, default=4000)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("runs/rgb/data"))
    args = parser.parse_args()
    app = launch()
    try:
        collect(app, args)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
