"""Independent fixture control and physical grades for closed-loop transfers."""

from contextlib import contextmanager

import mujoco as mj
import numpy as np

from .adaptive import AdaptivePick
from .eyes import capture
from .neural import DirectMotion
from .scene import BINS, COLORS, TABLE
from .sensors import drive_direct
from .servo import SIZE, servo_view
from .transfer import ReactivePlace
from .trays import arrange, centers, contained, set_center
from .workcells import PROFILES, Workcell

CASES = ("empty", "occupied", "moving", "redirect", "blocked", "combined", "chain")
STRESS = ("corner",)


@contextmanager
def laboratory(profile):
    cell = Workcell(profile, movable=True)
    with mj.Renderer(cell.w.m, height=SIZE, width=SIZE) as renderer:
        yield cell, renderer


def load_slots(cell, layout, dest, occupants, rng, *, inner_only=False):
    w = cell.w
    sides = [1 if layout[dest][1] < -0.19 else -1] if inner_only else rng.permutation([-1, 1])
    for obj, side in zip(occupants, sides):
        h = PROFILES[cell.profile][list(COLORS).index(obj)][-1] * 0.001
        xy = layout[dest] + rng.uniform(-0.004, 0.004, 2) + [0, 0.034 * side]
        w.d.joint(obj).qpos[:3] = [*xy, TABLE + 0.004 + h]
        w.d.joint(obj).qvel[:] = 0
    mj.mj_forward(w.m, w.d)
    for _ in range(48):
        w.step()
        if w.d.time > 0.36 and all(contained(w, obj, dest) for obj in occupants):
            return
    raise RuntimeError("Fixture failed to settle")


def trial(
    lab,
    pick,
    net,
    seed,
    case,
    *,
    baseline=None,
    record=None,
    freeze_center=False,
    projection="clearance",
):
    if case not in (*CASES, *STRESS):
        raise ValueError(case)
    cell, renderer = lab
    w = cell.w
    task = cell.reset(seed, novel=case == "combined")
    rng = np.random.default_rng(seed + 153)
    layout = centers(seed + 2031)
    dest, other = tuple(BINS) if seed % 2 == 0 else tuple(reversed(BINS))
    order = [task.body, *rng.permutation([o for o in COLORS if o != task.body]).tolist()]
    if case == "corner":
        # Force the outward slot to be the only free one, at either reach extreme.
        y = -0.328 if layout[dest][1] < -0.19 else -0.052
        layout[dest] = np.array([rng.uniform(0.35, 0.363), y])
    moving = case in ("moving", "redirect", "combined")
    if moving:
        axis = int(case == "redirect")
        onset = 7 if axis else 3
        limits = [0.304, 0.358]
        if axis:
            near = layout[dest][1] > -0.19
            limits = [-0.105, -0.053] if near else [-0.327, -0.275]
            layout[other][1] = -0.301 if near else -0.079
        x0, x1 = rng.permutation(limits)
        layout[dest][axis] = x0
    if case == "combined":
        w.m.camera("servo").pos[:] += np.random.default_rng(seed + 90).choice([-0.008, 0.008], 3)
    arrange(w, layout)
    occupants = order[1 : {"blocked": 3, "occupied": 2, "corner": 2}.get(case, 1)]
    if occupants:
        load_slots(cell, layout, dest, occupants, rng, inner_only=case == "corner")
    expected = {obj: dest for obj in occupants}
    schedule = [dest, dest, other] if case == "chain" else [dest]
    if case == "chain":
        rng.shuffle(schedule)
    row = {"profile": cell.profile, "seed": seed, "case": case, "steps": [], "success": False}

    def save(actor, rgb):
        if record is not None:
            record.append((w.d.qpos.copy(), w.d.mocap_pos.copy(), w.d.time, actor.skill, rgb))

    def settle(actor):
        w.hold()
        for t in range(32):
            w.step()
            if t % 4 == 3:
                save(actor, None)

    for obj, tray in zip(order, schedule):
        step = {"target": obj, "tray": tray}
        row["steps"].append(step)
        actor = AdaptivePick(pick, cell.prompts[obj], retry=True, recovery=net)
        start = w.pos(obj)
        for t in range(245):
            if case == "combined" and "push" not in step and w.tip[2] < 0.699:
                w.d.joint(obj).qvel[1] = 0.78 if start[1] < -0.19 else -0.78
                step["push"] = t
            rgb = capture(renderer, w.d)
            actor.rgb, actor.wrist = rgb
            save(actor, rgb[0])
            status = drive_direct(w, actor)
            if status:
                break
            for _ in range(4):
                w.step()
        settle(actor)
        step.update(
            pick=status or "TIMEOUT",
            pick_frames=t + 1,
            withdrawals=actor.withdrawals,
            retry=actor.retry_frame,
            lift_mm=round(float(w.pos(obj)[2] - start[2]) * 1000, 2),
            held=w.held,
        )
        if (
            status != "SUCCESS"
            or w.held != obj
            or step["lift_mm"] < 60
            or (case == "combined" and "push" not in step)
        ):
            return row
        actor = (
            DirectMotion("place", tray, baseline)
            if baseline
            else ReactivePlace(net, tray, track=not freeze_center, projection=projection)
        )
        for t in range(200):
            if moving and onset <= t <= onset + 10:
                xy = layout[tray].copy()
                xy[axis] = x0 + (x1 - x0) * (t - onset) / 10
                set_center(w, tray, xy)
                mj.mj_forward(w.m, w.d)
                step["slide_mm"] = round(float(xy[axis] - x0) * 1000, 1)
            actor.rgb = servo_view(renderer, w.d)
            save(actor, actor.rgb)
            status = drive_direct(w, actor)
            if status:
                break
            for _ in range(4):
                w.step()
        settle(actor)
        step.update(
            place=status or "TIMEOUT",
            place_frames=t + 1,
            contained=contained(w, obj, tray),
            retained=all(contained(w, n, b) for n, b in expected.items()),
        )
        if not baseline and actor.center is not None:
            step["center_error_mm"] = round(
                float(np.linalg.norm(actor.center - w.d.geom(tray).xpos[:2])) * 1000, 2
            )
            step["slot"] = actor.slot
            if projection != "off":
                step["adjustment_mm"] = round(actor.adjustment * 1000, 2)
            if actor.slot is not None:
                target = w.d.geom(tray).xpos[:2] + [0, (actor.slot * 2 - 1) * 0.034]
                step["slot_error_mm"] = round(
                    float(np.linalg.norm(w.pos(obj)[:2] - target)) * 1000, 2
                )
        if case == "blocked":
            step["held_after"] = w.held
            row["success"] = (
                status == "NO_VISIBLE_SLOT" and step["held_after"] == obj and step["retained"]
            )
            return row
        if status != "SUCCESS" or not step["contained"] or not step["retained"]:
            return row
        if moving and not np.isclose(step.get("slide_mm", 0), (x1 - x0) * 1000):
            return row
        expected[obj] = tray
    row["success"] = True
    return row
