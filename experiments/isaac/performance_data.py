"""Render wrist examples at randomized contacts on the new DJ panel."""

import argparse
from pathlib import Path

import numpy as np
from performance_board import build, position
from rgb_domain import TASKS, mount, vary
from run import launch

from taku_live.console_performance import KNOBS, PANEL, PARTS, SLIDERS, kind
from taku_live.console_scene import Layout
from taku_live.joint_policy import Actor, rz
from taku_live.joint_vision import Lens, frame


def capture(app, args):
    from pxr import Gf, UsdGeom
    from sensor import Camera
    from set_design import studio
    from stage import Stage, quat
    from taku import TIP, Taku

    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    l = position(Layout(args.seed, "loft"), args.seed)
    arm = Taku()
    stage = Stage(l)
    stage.robot(arm, Actor().starts[0])
    build(stage)
    studio(stage, booth=True, performance=True)
    stage.lights()
    cam = Camera(app, stage, 160, 160, depth=False)
    cam.look(Lens(np.array(PANEL) + [0, 0, 0.7], np.eye(3), 0.5))
    ops = {k: UsdGeom.Xformable(n).GetOrderedXformOps() for k, n in stage.bodies.items()}

    def pose(key, p, r):
        ops[key][0].Set(Gf.Vec3d(*p.tolist()))
        ops[key][1].Set(quat(r))

    for _ in range(14):
        app.update()
    samples = []
    groups = [
        [k for k in PARTS if kind(k) not in (*SLIDERS, *KNOBS)],
        ["pitchA", "pitchB", "cross", "cross"],
        ["jogA", "jogB", "filterA", "filterB"],
    ]
    for i in range(args.count):
        if i % 14 == 0:
            vary(stage, rng, "loft")
        group = 2 if args.turn else i % 3
        part = rng.choice(groups[group])
        task = ["key", "level", "dial"][group]
        shift = rng.uniform(-0.033, 0.033) if group == 1 else 0.0
        angle = rng.uniform(-1.35, 1.35) if group == 2 else 0.0
        x, y = PARTS[part]
        base = l.origin + l.axes @ [x, y + shift, 0]
        pose(part, base + l.axes[:, 2] * (0.040 if group == 2 else 0.0), l.axes @ rz(angle))
        target = base + l.axes[:, 2] * (0.05 if group == 0 else 0.025)
        width = (0.021, 0.019, 0.023)[group]
        near = rng.random() < 0.42
        err = rng.uniform(-0.008, 0.008, 2) if near else rng.uniform(-0.015, 0.015, 2)
        h = rng.uniform(-0.006, 0.010) if near else rng.uniform(0.006, 0.074)
        p = target + np.r_[err, h]
        yaw = rng.uniform(-0.12, 0.12)
        gap = 0.034
        if group == 2 and near and rng.random() < 0.38:
            gap = 0.023
            yaw = rng.uniform(-1.15, 1.15)
        if args.turn:
            # Closed fingers, realistic slip, off-center grasps and small
            # pointer offsets are underrepresented in the approach dataset.
            gap = rng.uniform(0.020, 0.025)
            yaw = angle + rng.uniform(-0.42, 0.42)
            p = target + rng.uniform(-1, 1, 3) * [0.005, 0.004, 0.005]
            h = float(p[2] - target[2])
        r = frame(np.r_[rng.uniform(-0.032, 0.032, 2), 1.0]) @ rz(yaw)
        wrist = p - r @ TIP
        pose("link6", wrist, r)
        for j, sign in ((7, -1), (8, 1)):
            pose(f"link{j}", wrist + r @ (arm.offsets[j] + np.array([0, gap * sign, 0])), r)
        lens = mount(rng)
        view = Lens(p + r @ lens.origin, r @ lens.rotation, lens.tangent)
        cam.read(view, frames=1)
        rgb, _ = cam.read(view, frames=2)
        rot = r.T @ l.axes
        label = np.r_[
            r.T @ (target - p),
            width,
            shift,
            (rot @ rz(angle))[:2, 0],
            rot[1, 0],
            rot[:2, 2],
            gap,
            h,
        ]
        samples.append((rgb.copy(), label, TASKS.index(task)))
        if len(samples) == 200 or i == args.count - 1:
            rgb, y, t = map(np.stack, zip(*samples))
            file = args.out / f"deck-{args.seed}-{i:05d}.npz"
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp, rgb=rgb, y=y, task=t)
            tmp.replace(file)
            print("EXAMPLES", args.seed, i + 1, flush=True)
            samples = []


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=894)
    parser.add_argument("--count", type=int, default=1800)
    parser.add_argument("--turn", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/set/data"))
    args = parser.parse_args()
    app = launch()
    try:
        capture(app, args)
    finally:
        app.close()
