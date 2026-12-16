"""Randomize tray poses, object occupancy, illumination and gripper occlusion."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from taku_live.scene import BINS, COLORS, TABLE
from taku_live.servo import SIZE, servo_view
from taku_live.trays import arrange, centers
from taku_live.workcells import PROFILES, TRAIN, Workcell


def collect(job):
    profile, start, n, out = job
    cell = Workcell(profile, movable=True)
    w = cell.w
    rng = np.random.default_rng(start)
    rows = []
    with mj.Renderer(w.m, height=SIZE, width=SIZE) as renderer:
        for j in range(n):
            seed = start + j
            cell.reset(seed, novel=False)
            layout = centers(seed + 1756)
            arrange(w, layout)
            name = tuple(BINS)[int(rng.integers(2))]
            center = layout[name]
            slot = rng.integers(0, 2, 2)
            names = list(rng.permutation(list(COLORS)))
            obj = names.pop()
            for side, occupied in enumerate(slot):
                if occupied:
                    other = names.pop()
                    height = PROFILES[profile][list(COLORS).index(other)][-1] * 0.001
                    p = center + rng.uniform(-0.012, 0.012, 2) + [0, (2 * side - 1) * 0.034]
                    w.d.joint(other).qpos[:3] = [*p, TABLE + 0.004 + height]
            xy = np.array([0.225, -0.19])
            # Keep occupancy labels visible from the initial carrying pose.
            if j % 3 == 0:
                xy += (center - xy) * rng.uniform(0.1, 0.94)
            xyz = np.r_[xy + rng.uniform(-0.008, 0.008, 2), rng.uniform(0.734, 0.757)]
            w.d.qpos[w.c.q] = w.c.solve(xyz, w.home)
            w.d.joint(obj).qpos[:3] = xyz + [0, 0, 0.010]
            mj.mj_forward(w.m, w.d)
            rgb = servo_view(renderer, w.d)
            rows.append((rgb, int(name == "right"), center, slot))
    file = out / f"{profile}.npz"
    np.savez_compressed(
        file, **{k: np.stack(v) for k, v in zip(("rgb", "index", "center", "slot"), zip(*rows))}
    )
    return {"profile": profile, "start": start, "count": n, "file": file.name}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--count", type=int, default=720, help="Frames per geometry profile")
    parser.add_argument("--seed", type=int, default=25000)
    parser.add_argument("--out", type=Path, default=Path("runs/tray-data"))
    args = parser.parse_args()
    if min(args.workers, args.count) < 1 or args.seed < 0:
        parser.error("Invalid input range")
    args.out.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        shards = list(
            pool.map(
                collect,
                [
                    (p, args.seed + i * args.count, args.count, args.out)
                    for i, p in enumerate(TRAIN)
                ],
            )
        )
    info = {
        "engine": mj.mj_versionString(),
        "workers": args.workers,
        "shards": shards,
        "elapsed_s": round(perf_counter() - start, 2),
    }
    (args.out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)
