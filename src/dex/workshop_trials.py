"""One episode per reset. Physical state is reserved for setup and handoff scoring."""

from contextlib import contextmanager

import mujoco as mj
import numpy as np

from .sensors import drive_direct
from .workshop import Actor
from .workshop_orders import installed, panel, validate
from .workshop_scene import BODY, PARTS, PROFILES, SIZE, SLOTS, TOP, TRAVEL, Workshop, observe


@contextmanager
def laboratory(profile):
    b = Workshop(profile)
    with mj.Renderer(b.m, height=SIZE, width=SIZE) as r:
        yield b, r


def audit(b, positions, held, opened):
    w = b.w
    if abs(b.slide - (TRAVEL if opened else 0)) > 0.006 or abs(b.d.joint("rail").qvel[0]) > 0.012:
        return "RAIL", 0.0
    contacts = {tuple(sorted([b.m.geom(g).name for g in c.geom])) for c in b.d.contact}
    max_error = 0.0
    h = PROFILES[b.profile][3]
    for i, name in enumerate(BODY):
        p = w.pos(name)
        if i == held:
            if p[2] < 0.75 or w.contacts(name) != 2:
                return "LIFT", 0.0
            continue
        slot = positions[i]
        center = b.carrier(slot) if slot < 3 else b.socket(slot - 3)
        prefix = f"carrier{slot}" if slot < 3 else f"rim{slot - 3}"
        supported = any(tuple(sorted((name, f"{prefix}_{k}"))) in contacts for k in (-1, 1))
        v = b.d.joint(name).qvel
        error = float(np.linalg.norm(p[:2] - center) * 1000)
        max_error = max(max_error, error)
        if w.contacts(name) or not supported or abs(p[2] - TOP - h) > 0.0018 or error > 10:
            return "SEAT_" + PARTS[i].upper(), max_error
        if (
            np.linalg.norm(v[:3]) > 0.018
            or np.linalg.norm(v[3:]) > 0.42
            or b.d.body(name).xmat[8] < 0.996
        ):
            return "UNSTABLE", max_error
    return None, max_error


def execute(lab, actor, record=None, debug=None):
    b, r = lab
    w = b.w
    peak = 0.0
    rail_grip = False
    for _ in range(195):
        if actor.wants_image():
            actor.rgb = observe(r, b.d)
        if record:
            record(b, actor)
        result = drive_direct(w, actor)
        if debug:
            debug(b, actor, result)
        if result:
            break
        for _ in range(4):
            w.step()
            if actor.skill == "press" and w.contacts("test_switch") > 0:
                peak = max(peak, float(b.d.joint("push").qpos[0]))
        if actor.skill == "slide" and actor.phase == 3 and w.contacts("drawer") == 2:
            rail_grip = True
    w.hold()
    for j in range(16):
        w.step()
        if record and j % 4 == 3:
            record(b, actor)
    data = {
        "action": actor.action,
        "frames": actor.frames,
        "updates": actor.used,
        "phase": actor.phase,
        "status": result or "TIMEOUT",
    }
    if actor.skill == "slide":
        data.update(travel_mm=round(b.slide * 1000, 3), gripped=rail_grip)
    if actor.skill == "press":
        data["stroke_mm"] = round(peak * 1000, 3)
    return data


def mission(lab, net, seed, start, order, *, record=None, event=None, debug=None):
    b, r = lab
    setup = installed(start)
    b.reset(seed, installed=setup)
    # Audit ledger only. Targets are always computed from the current camera frame.
    physical = [setup[i] + 3 if i in setup else int(b.carriers[i]) for i in range(3)]
    row = {"seed": seed, "profile": b.profile, "start": start, "steps": [], "success": False}

    def fail(reason):
        row["failure"] = reason
        return row

    if audit(b, physical, None, False)[0]:
        return fail("INVALID_SETUP")
    rgb = observe(r, b.d)
    try:
        board = net.read(rgb)
        if board.opened or panel(board) != start:
            return fail("WRONG_START")
        if callable(order):
            order = order(rgb)
        validate(panel(board), order)
    except ValueError as exc:
        return fail(str(exc))
    row.update(goal=order.goal, plan=order.calls, test=order.test)
    held = None
    opened = False
    if event:
        event(row, rgb)
    for call in order.calls:
        expected = list(board.locations)
        if call == "return_part":
            empty = next((j for j in range(3) if j not in expected), None)
            if empty is None:
                return fail("NO_STORAGE")
            call = "store_" + SLOTS[empty]
        if call.startswith("pick_") and board.locations[PARTS.index(call[5:])] is None:
            return fail("NO_VISIBLE_PART")
        actor = Actor(net, call, board, held)
        step = execute(lab, actor, record, debug)
        row["steps"].append(step)
        if step["status"] != "SUCCESS":
            return fail(step["status"])
        if actor.skill == "slide":
            opened = call == "open_drawer"
            if not step["gripped"]:
                return fail("NO_HANDLE_CONTACT")
        elif actor.skill == "lift":
            held = actor.index
            board.locations = tuple(None if j == held else s for j, s in enumerate(board.locations))
        elif actor.skill == "seat":
            physical[held] = actor.index
            expected[held] = actor.index
            ctr = b.carrier(actor.index) if actor.index < 3 else b.socket(actor.index - 3)
            step["landing_mm"] = round(
                float(np.linalg.norm(b.w.pos(BODY[held])[:2] - ctr) * 1000), 3
            )
            held = None
        elif step["stroke_mm"] < 4 or b.d.joint("push").qpos[0] > 0.0015:
            return fail("SWITCH")
        reason, error = audit(b, physical, held, opened)
        step.update(physical=not reason, max_error_mm=round(error, 3))
        if reason:
            return fail(reason)
        if actor.skill == "press":
            b.verified = True
            for i in range(3):
                b.m.geom(f"lamp_{i}").rgba[:3] = [0.15, 1.0, 0.40]
        if held is None:
            rgb = observe(r, b.d)
            try:
                board = net.read(rgb)
            except ValueError as exc:
                return fail(str(exc))
            if board.opened != opened:
                return fail("SLIDE_MISMATCH")
            for s, got in zip(expected, board.locations):
                if s is None and call == "open_drawer":
                    if got is None or got >= 3:
                        return fail("INVENTORY_MISMATCH")
                elif got != (None if not opened and s is not None and s < 3 else s):
                    return fail("INVENTORY_MISMATCH")
        if event:
            event(row, rgb if held is None else None)
    if panel(board) != order.goal or b.verified != order.test:
        return fail("WRONG_ASSEMBLY")
    row["success"] = True
    return row
