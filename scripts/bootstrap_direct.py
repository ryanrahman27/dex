"""Fit a demonstration prior. Only this offline teacher uses inverse kinematics."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from taku_live.neural import LABELS, POWERS, SCHEMA, clock_features, features, pooled
from taku_live.runtime import BUNDLED
from taku_live.scene import BINS, COLORS, TABLE
from taku_live.servo import SIZE, ServoNet, servo_view
from taku_live.sim import HOVER, World


def demonstrate(w, xy, pick):
    """Generate synchronized arm demonstrations for cloning, with a clear end pose."""
    home = np.array([0.225, -0.19, HOVER])
    above = np.r_[xy, HOVER]
    low = np.r_[xy, TABLE + (0.010 if pick else 0.026)]
    q = w.home
    commands = []
    a, b = (0.033, 0.004) if pick else (0.004, 0.033)
    for start, end, n, grip in [
        (home, above, 20, a),
        (above, above, 4, a),
        (above, low, 21, a),
        (low, low, 4, a),
        (low, low, 10, b),
        (low, above, 17, b),
        (above, home, 21, b),
        (home, home, 12, b),
    ]:
        for t in np.linspace(1 / n, 1, n):
            f = (1 - np.cos(t * np.pi)) / 2
            q = w.c.solve((1 - f) * start + f * end, q)
            commands.append(np.r_[q, grip, float(len(commands) >= 102)])
    return np.array(commands)


def ridge(x, y, l2=1e-6):
    return np.linalg.solve(x.T @ x + l2 * np.eye(x.shape[1]), x.T @ y)


def fit_motor(w, rng, pick):
    if pick:
        codes = rng.uniform([-0.64, -1.1], [0.94, 1.1], (96, 2))
        xy = codes * [0.04, 0.12] + [0.18, -0.19]
    else:
        codes = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        xy = codes * [0.026, 0.092] + [0.301, -0.19]
    actions = np.stack([demonstrate(w, p, pick) for p in xy])
    n, t, d = actions.shape
    basis = clock_features(np.arange(t))
    # Project motor labels into a continuous time/goal tensor product basis.
    use = np.ones(len(POWERS), bool) if pick else (POWERS <= 1).all(1)
    mapping = ridge(features(codes)[:, use], actions.reshape(n, -1)).reshape(-1, t, d)
    weights = np.zeros((basis.shape[1], len(POWERS), d))
    weights[:, use] = ridge(basis, mapping.transpose(1, 0, 2).reshape(t, -1)).reshape(
        len(weights), -1, d
    )
    predicted = np.einsum("tk,nj,kjd->ntd", basis, features(codes), weights)
    print(
        "BC joint RMSE (rad)",
        np.sqrt(np.mean((predicted[:, :, :7] - actions[:, :, :7]) ** 2)),
        flush=True,
    )
    # Distill error feedback from perturbed demonstrations. Train on delayed
    # encoders so the controller can correct lag without the teacher at runtime.
    q = actions[:, :, :7]
    dq = np.gradient(q, axis=1) / 0.04
    measured = q + rng.normal(0, 0.012, q.shape) - 0.016 * dq
    width = np.clip(actions[:, :, 7] * 2, 0.042, 0.066)
    sensors = np.concatenate([measured, dq, width[:, :, None] / 0.066], axis=2)
    residual = np.zeros_like(actions)
    residual[:, :, :7] = 0.08 * (q - measured) - 0.001 * dq
    fb = np.concatenate([q - measured, sensors[:, :, 7:], np.ones((n, t, 1))], axis=2)
    feedback = ridge(fb.reshape(-1, 16), residual.reshape(-1, 9))
    # The demonstration annotations indicate when a held object or wrist
    # obscures the target. The learned recurrent gate is refined by returns.
    times = np.broadcast_to(np.arange(t) / 100, (n, t))
    annotated = (times < (0.27 if pick else 0.09)).astype(float)
    design = np.concatenate([np.ones((n, t, 1)), times[:, :, None], sensors], axis=2)
    design = design.reshape(-1, 17)
    memory = np.zeros(17)
    penalty = np.diag([0.0001, 0.00002, *([0.04] * 15)]) * n
    for _ in range(18):
        prob = 1 / (1 + np.exp(-np.clip(design @ memory, -40, 40)))
        grad = design.T @ (prob - annotated.ravel()) + penalty @ memory
        hess = (design.T * (prob * (1 - prob))) @ design + penalty
        memory -= np.linalg.solve(hess, grad)
    return weights, memory, feedback


def fit_readout(w, net, rng):
    """Learn a continuous placement code and full-tray score from image features."""
    rows = []
    labels = []
    with mj.Renderer(w.m, height=SIZE, width=SIZE) as renderer:
        for i in range(160):
            w.reset(1000 + i)
            names = list(rng.permutation(list(COLORS)))
            # Draw training scenes with a held object and up to two previous placements.
            w.d.joint(names.pop()).qpos[:3] = [0.225, -0.19, 0.753]
            counts = [0, 0]
            for _ in range(i % 3):
                side = int(rng.integers(2))
                xy = np.array(tuple(BINS.values())[side]) + rng.uniform(-0.004, 0.004, 2)
                xy[0] += 0.026 if counts[side] == 0 else -0.026
                w.d.joint(names.pop()).qpos[:3] = [*xy, TABLE + 0.025]
                counts[side] += 1
            mj.mj_forward(w.m, w.d)
            rgb = servo_view(renderer, w.d)
            _, _, heat = net.encode(rgb)
            rows.append(pooled(heat))
            labels.append([[10 if n == 0 else -10, 5 if n == 2 else -5] for n in counts])
    return np.stack([ridge(np.stack(rows), np.array(labels)[:, s], 0.02) for s in range(2)])


def bootstrap(out, seed):
    w = World()
    rng = np.random.default_rng(seed)
    net = ServoNet(BUNDLED / "vision" / "servo.json")
    weights = dict(net.params)
    motor, memory, feedback = zip(*(fit_motor(w, rng, pick) for pick in (True, False)))
    weights.update(motor=motor, memory=memory, feedback=feedback, readout=fit_readout(w, net, rng))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        schema=SCHEMA,
        labels=LABELS,
        **{name: np.asarray(v, dtype=np.float32) for name, v in weights.items()},
    )
    print("Saved", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--out", type=Path, default=Path("runs/direct-prior.npz"))
    args = parser.parse_args()
    bootstrap(args.out, args.seed)
