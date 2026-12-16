"""Physical evaluation and training harness. Never import this module into a policy."""

from contextlib import contextmanager

import mujoco as mj
import numpy as np

from .adaptive import AdaptivePick
from .eyes import capture
from .neural import DirectMotion
from .scene import COLORS
from .sensors import drive_direct
from .servo import SIZE
from .workcells import PALETTE, Workcell


@contextmanager
def laboratory(profile):
    cell = Workcell(profile)
    with mj.Renderer(cell.w.m, height=SIZE, width=SIZE) as renderer:
        yield cell, renderer


def trial(
    lab, net, seed, case="normal", *, baseline=False, record=None, retry=False, recovery=None
):
    cell, renderer = lab
    task = cell.reset(seed, novel=case in ("palette", "combined"))
    w = cell.w
    name = task.body
    idx = np.linalg.norm(PALETTE - task.goal, axis=1).argmin()
    if baseline and case in ("palette", "combined"):
        raise ValueError("The fixed-label baseline cannot request new colors")
    actor = (
        DirectMotion("pick", tuple(COLORS)[idx], net)
        if baseline
        else AdaptivePick(net, task.goal, retry=retry, recovery=recovery)
    )
    start = w.pos(name)
    if case == "combined":
        # Held-out shift beyond the training camera jitter, with a later impact.
        w.m.camera("servo").pos[:] += np.random.default_rng(seed + 90).choice([-0.008, 0.008], 3)
        mj.mj_forward(w.m, w.d)
    event = None
    wrist_updates = 0
    status = None
    alignment = None
    for tick in range(245 if retry else 160):
        if event is None and case in ("late", "early", "no_wrist", "restart", "combined"):
            trigger = 0.699 if case == "combined" else 0.716
            if (case == "early" and tick == 7) or (case != "early" and w.tip[2] < trigger):
                event = tick
                if case == "restart":
                    w.hold()
                    actor = AdaptivePick(net, task.goal, retry=retry, recovery=recovery)
                else:
                    speed = 0.78 if case == "combined" else 0.65
                    w.d.joint(name).qvel[1] = speed if start[1] < -0.19 else -speed
        rgb = capture(renderer, w.d)
        actor.rgb = rgb[0]
        if not baseline:
            actor.wrist = rgb[1] if case != "no_wrist" else np.zeros_like(rgb[1])
        if record is not None:
            record.append((w.d.qpos.copy(), rgb.copy(), w.d.time))
        status = drive_direct(w, actor)
        if not baseline and actor.gate and actor.closing < 0.1:
            wrist_updates += 1
        if alignment is None and w.desired[-1] < 0.015:
            alignment = float(np.linalg.norm(w.tip[:2] - w.pos(name)[:2]))
        if status:
            break
        for _ in range(4):
            w.step()
    w.hold()
    for i in range(30):
        w.step()
        if record is not None and i % 4 == 3:
            record.append((w.d.qpos.copy(), None, w.d.time))
    lift = float(w.pos(name)[2] - start[2])
    held = w.held
    success = bool(status == "SUCCESS" and held == name and lift >= 0.060)
    if case in ("early", "late", "no_wrist", "restart", "combined") and event is None:
        success = False
    return {
        "seed": seed,
        "profile": task.profile,
        "case": case,
        "target": name,
        "frames": tick + 1,
        "event_frame": event,
        **({"retry_frame": actor.retry_frame} if retry else {}),
        **({"withdrawals": actor.withdrawals} if recovery else {}),
        "status": status or "TIMEOUT",
        "wrist_updates": wrist_updates,
        "held": held,
        "lift_mm": round(1000 * lift, 2),
        "error_mm": None if alignment is None else round(alignment * 1000, 2),
        "success": success,
    }
