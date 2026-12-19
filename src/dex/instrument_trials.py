"""Full physics rollouts. Only the scorer reads fixture state."""

from contextlib import contextmanager

import mujoco as mj
import numpy as np

from .instrument import Actor, check, pair, reading
from .instrument_scene import PROFILES, SIZE, SPAN, STROKE, Instrument
from .sensors import proprioception


@contextmanager
def lab(profile):
    bench = Instrument(profile)
    with mj.Renderer(bench.m, SIZE, SIZE) as camera:
        yield bench, camera


def score(b, name, target):
    """Independent physical judgement after release, never used to choose an action."""
    d = b.d
    if name != "plug":
        j, scale = ("tune", SPAN) if name == "dial" else ("trim", STROKE)
        value = 50 + 100 * d.joint(j).qpos[0] / scale
        err = float(abs(value - target))
        good = err <= 2 and abs(d.joint(j).qvel[0]) < 0.012 * scale
        return {"actual": round(float(value), 3), "error": round(err, 3), "passed": bool(good)}
    lead = d.body("plug")
    vec = lead.xmat.reshape(3, 3)[:, 0]
    base = lead.xpos - d.body("port").xpos
    tip = base + 0.048 * vec
    clearance = PROFILES[b.profile][-1]
    stable = (
        abs(base[2] - 0.016) < 0.002
        and lead.xmat[8] > 0.994
        and np.linalg.norm(d.joint("lead").qvel[:3]) < 0.01
    )
    seated = (
        0.024 <= tip[0] <= 0.0305
        and abs(tip[1]) < clearance + 0.0005
        and abs(tip[2] - 0.016) < 0.0044
        and vec[0] > 0.984
    )
    passed = stable and (seated if target else tip[0] < -0.025)
    return {
        "depth_mm": round(float(1000 * tip[0]), 3),
        "cross_mm": round(float(1000 * tip[1]), 3),
        "yaw_deg": round(float(np.rad2deg(np.arctan2(vec[1], vec[0]))), 2),
        "passed": bool(passed),
    }


def capture(env, stress):
    b, camera = env
    rgb = b.image(camera, noise=8 if stress else 3)
    if stress and b.noise.random() < 0.24:
        start = int(b.noise.integers(0, 222))
        rgb[start : start + 34] = 0
    return rgb


def scan(env, net, name, stress):
    for _ in range(10):
        rgb = capture(env, stress)
        if np.any(~rgb.any(axis=(1, 2))):
            continue
        points = net.see(rgb)
        try:
            pair(points, name)
            return points, rgb
        except ValueError:
            pass
    raise ValueError("OCCLUDED")


def execute(env, actor, stress=False, kick=False, record=None):
    b, _ = env
    w = b.w
    history = []
    pressed = False
    pushed = False
    shift = 0.0
    moved = 0
    names = {"plug": "plug", "fader": "carriage", "dial": "spinner"}
    while True:
        if not history or actor.phase != history[-1]:
            history.append(actor.phase)
        transport = actor.phase == "translate" and actor.name == "plug" and actor.target == 100
        if (actor.phase == "reach" and actor.frames % 7 == 4) or (
            transport and actor.frames % 4 == 0
        ):
            actor.rgb = capture(env, stress)
        if record:
            record(b, actor)
        s = proprioception(w)
        s[:7] += b.noise.normal(0, 0.00055 if stress else 0.00015, 7)
        s[14] += b.noise.normal(0, 0.004 if stress else 0.001)
        status, cmd = actor.step(s)
        if status:
            break
        if stress and actor.frames % 9 == 2:
            w.step()
            delay = 1
        else:
            delay = 0
        w.desired = np.clip(cmd, *w.c.limits.T)
        if kick and transport and moved < 6:
            if not moved:
                shift = float(b.noise.choice([-0.007, 0.007]))
            # The socket is mounted on a positioning slide. Move only the
            # fixture, never the free plug, and finish before contact.
            b.d.mocap_pos[b.m.body("port").mocapid[0], 1] += shift / 6
            moved += 1
        # A single applied force pulse. The controller receives no event flag.
        if kick and not pushed and actor.phase == "open" and actor.count == 6:
            if actor.name == "dial":
                b.d.qfrc_applied[b.m.joint("tune").dofadr[0]] = b.noise.choice([-0.018, 0.018])
            elif actor.name == "fader":
                b.d.qfrc_applied[b.m.joint("trim").dofadr[0]] = b.noise.choice([-0.45, 0.45])
            pushed = True
        for _ in range(4 - delay):
            w.step()
        b.d.qfrc_applied[:] = 0
        if actor.phase in ("arc", "translate", "advance") and w.contacts(names[actor.name]) == 2:
            pressed = True
    w.hold()
    for _ in range(12):
        w.step()
    return {
        "status": status,
        "primitives": history,
        "frames": actor.frames,
        "updates": actor.used,
        "pinch": pressed,
        "tracked": actor.tracked,
        "shift_mm": round(shift * 1000, 2),
    }


def mission(env, net, seed, goals, *, stress=False, retries=2, record=None, event=None):
    b, _ = env
    b.reset(seed)
    row = {"seed": seed, "profile": b.profile, "stress": stress, "steps": [], "success": False}
    if callable(goals):
        goals = goals(capture(env, False))
    row["plan"] = check(goals)
    if event:
        event(row, None)
    requested = {}
    for name, target in goals:
        step = {"name": name, "target": target, "attempts": []}
        row["steps"].append(step)
        requested[name] = target
        try:
            points, rgb = scan(env, net, name, stress)
            step["before"] = round(float(reading(points, name)), 2)
            if event:
                event(row, rgb)
            for trial in range(1 + retries):
                estimate = reading(points, name)
                if abs(estimate - target) <= 1.3:
                    break
                actor = Actor(net, points, name, target, trial)
                roll = execute(env, actor, stress, stress and not trial, record)
                # This telemetry is logged for analysis only.
                roll["score"] = score(b, name, target)
                step["attempts"].append(roll)
                if roll["status"] in ("BLOCKED", "TIMEOUT", "NOT_OPEN"):
                    raise ValueError(roll["status"])
                points, rgb = scan(env, net, name, stress)
                if event:
                    event(row, rgb)
            step["seen"] = round(float(reading(points, name)), 2)
            step.update(score(b, name, target))
            if abs(step["seen"] - target) > 2:
                raise ValueError("UNCONFIRMED")
        except ValueError as exc:
            row["failure"] = str(exc)
            step.update(score(b, name, target))
            return row
    row["final"] = {name: score(b, name, value) for name, value in requested.items()}
    row["success"] = all(s["passed"] for s in [*row["steps"], *row["final"].values()])
    if not row["success"]:
        row["failure"] = "AUDIT"
    return row
