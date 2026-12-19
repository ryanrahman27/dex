"""Closed-loop stacking missions with an independent physical audit at handoffs."""

from contextlib import contextmanager

import mujoco as mj
import numpy as np

from .hanoi import PADS, PIECES, StackSkill, moved, plan
from .hanoi_scene import SIZE, Bench, observe
from .sensors import drive_direct


@contextmanager
def laboratory(profile):
    b = Bench(profile)
    with mj.Renderer(b.m, height=SIZE, width=SIZE) as r:
        yield b, r


def run_skill(lab, actor, record=None, debug=None):
    b, r = lab
    w = b.w
    for _ in range(155):
        if actor.wants_image():
            actor.rgb = observe(r, b.d)
        if record:
            record(b, actor)
        result = drive_direct(w, actor)
        if debug:
            debug(w, actor, result)
        if result:
            break
        for _ in range(4):
            w.step()
    w.hold()
    for j in range(16):
        w.step()
        if record and j % 4 == 3:
            record(b, actor)
    return {
        "skill": actor.skill,
        "status": result or "TIMEOUT",
        "frames": actor.frames,
        "phase": actor.phase,
        "updates": actor.used,
    }


def mission(lab, net, seed, start, goals, *, record=None, debug=None, observe_board=None):
    b, r = lab
    b.reset(seed, start)
    w = b.w
    row = {
        "seed": seed,
        "profile": b.profile,
        "start": start,
        "goals": [],
        "moves": [],
        "success": False,
    }
    current = start

    def fail(reason):
        row["failure"] = reason
        return row

    if not b.grade(start):
        return fail("INVALID_SETUP")
    if callable(goals):
        goals = goals(observe(r, b.d))
    if not 1 <= len(goals) <= 4 or any(
        len(g) != 3 or any(x not in range(3) for x in g) for g in goals
    ):
        return fail("INVALID_GOAL")
    row["goals"] = [tuple(g) for g in goals]
    for goal in row["goals"]:
        for _ in range(15):
            rgb = observe(r, b.d)
            try:
                state, pads, centers = net.board(rgb)
            except ValueError as exc:
                return fail(str(exc))
            if state != current:
                return fail("PERCEPTION_MISMATCH")
            if observe_board:
                observe_board(row, rgb)
            if state == goal:
                break
            i, dst = plan(state, goal)[0]
            try:
                nxt = moved(state, i, dst)
            except ValueError:
                return fail("ILLEGAL_MOVE")
            src = state[i]
            move = {"piece": PIECES[i], "from": PADS[src], "to": PADS[dst], "calls": []}
            row["moves"].append(move)
            for skill, col, level, xy in (
                ("lift", src, state.count(src) - 1, centers[i]),
                ("stack", dst, state.count(dst), pads[dst]),
            ):
                actor = StackSkill(net, skill, i, col, level, xy)
                step = run_skill(lab, actor, record, debug)
                step["layer"] = level
                step["physical"] = b.grade(current, i) if skill == "lift" else b.grade(nxt)
                step["error_mm"] = round(
                    float(np.linalg.norm(w.pos(PIECES[i])[:2] - b.d.geom(PADS[col]).xpos[:2]))
                    * 1000,
                    2,
                )
                move["calls"].append(step)
                if step["status"] != "SUCCESS":
                    return fail(step["status"])
                if not step["physical"]:
                    return fail("PHYSICAL_" + skill.upper())
            current = nxt
        else:
            return fail("MOVE_LIMIT")
    row["success"] = True
    return row
