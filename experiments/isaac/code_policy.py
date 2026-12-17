"""A bounded, feedback-based waypoint language for the direct control baseline.

Interpret only the documented expressions. No Python execution or simulator access.
"""

import ast
import math
import operator

import numpy as np

from taku_live.joint_policy import rz

INSTRUCTIONS = "You are controlling the simulated Taku robot directly. Write a complete Python-subset motion program for the whole user instruction in one response, using the attached randomized overhead RGB image for visual estimates. No learned skill library or IK code is available to you. Your low-level interface is a feedback-controlled Cartesian servo, which maps each absolute target to motors with a damped Jacobian at 30 Hz. Use only unindented lines of this form:\nmove('patch','reach',x,y,z,yaw,gap,ticks)\nYou may also assign numeric variables, e.g. px=190. Only + - * / and parentheses are allowed in numeric expressions. Variables x,y,z,yaw,gap always read the measured hand state at the start of each line. No other syntax except # comments. No functions, loops, keyword arguments, tuples or imports. Return plain source only. The first 2 arguments are logging labels only. First label must be the current one of patch,level,dial,key in request order. Second label one of reach,grasp,insert,slide,rotate,press,lift,release,retract. End each task with a retract call with gripper open above its control. You must command every pose yourself.\nUnits mm, degrees, ticks. Command the hand tip XYZ, absolute yaw (positive counterclockwise from world X), finger HALF gap between 0-34 mm. Wrist vertical, fingers separated along Y at yaw=0. Servo approaches target for specified ticks at most 8 mm/tick translation, 5 deg/tick rotation. Joint targets limited to 0.14 rad per tick. Use enough ticks to reach target and settle. Hold position for at least 7 ticks to grip/release. Take care to avoid the rest of the console by travelling high. At most 65 calls, 1-90 ticks each and at most 800 ticks total. x bounds 100..425, y -415..0, z 680..850, yaw -130..130. No access to simulator state, cameras are uncalibrated. The task is judged from physical motion, not source labels."
CONTEXT = "Initial finger half gap 34, hand tip (211.8,-93.6,787.3) yaw 26.35. The nominal panel center in world mm is (260,-202,683), shifted randomly within 18 mm in XY and 8 mm Z. It is tilted and yawed up to 4.4 degrees. Overhead photo has about 460 mm square field of view, +X approximately right, +Y approximately up, optical center near (260,-202). Nominal instrument centers relative to panel in mm: guided plug (-66,-84), level (+66,-84), filter dial (-66,+84), record (+66,+84). Controls have small random position offsets too. Initially guided plug is at -24 mm offset along panel Y. Push it 48 mm along positive local Y to seat. Fader travel -33 mm (0 percent) to +33 (100 percent) relative to its own center along Y. Dial pointer is a raised bar pointing to the current angle from local +X. Rotate by difference to reach desired absolute angle. Record key moves along -Z up to 9 mm and springs back. Nominal tip height at grips is about 708 mm; reach at clearance around 780. Plug, slider and dial half-widths on this model approximately 17,19,23 mm, respectively. For pinch request around 6-8 mm less than their radius. Operate key with closed fingers starting around z=735, push down about 21 mm and lift. Absolute success limits: 1.5 mm plug, 3 percentage points level, 4 degrees dial, 7-10 mm key travel followed by release. Each task ends at clearance with open gripper. Use your own estimates from the image."

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
SENSORS = ("x", "y", "z", "yaw", "gap")
PHASES = {"reach", "grasp", "insert", "slide", "rotate", "press", "lift", "release", "retract"}


def number(node, env):
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        result = node.value
    elif isinstance(node, ast.Name) and node.id in env:
        result = env[node.id]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        result = number(node.operand, env) * (-1 if isinstance(node.op, ast.USub) else 1)
    elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
        a, b = number(node.left, env), number(node.right, env)
        if isinstance(node.op, ast.Div) and b == 0:
            raise ValueError("Division by zero")
        result = OPS[type(node.op)](a, b)
    else:
        raise ValueError("Expected a numeric expression")
    if not -1e7 <= result <= 1e7:
        raise ValueError("Numeric expression out of bounds")
    return float(result)


def parse(source, tasks):
    if not isinstance(source, str) or len(source) > 12000:
        raise ValueError("Program too long")
    if source.strip().startswith("```"):
        source = "\n".join(source.strip().splitlines()[1:-1])
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Malformed program") from exc
    if len(list(ast.walk(tree))) > 2200:
        raise ValueError("Program too complex")
    names = dict.fromkeys(SENSORS, 1.0)
    instructions = []
    labels = []
    ticks = 0
    calls = 0
    for line in tree.body:
        if (
            isinstance(line, ast.Assign)
            and len(line.targets) == 1
            and isinstance(line.targets[0], ast.Name)
        ):
            var = line.targets[0].id
            if var in SENSORS or var == "move":
                raise ValueError("Read-only name")
            names[var] = number(line.value, names)
            instructions.append((var, line.value))
            continue
        valid_call = isinstance(line, ast.Expr) and isinstance(line.value, ast.Call)
        if not valid_call:
            raise ValueError("Only assignments and move calls allowed")
        call = line.value
        if (
            not isinstance(call.func, ast.Name)
            or call.func.id != "move"
            or call.keywords
            or len(call.args) != 8
        ):
            raise ValueError("Expected move with eight positional arguments")
        task, phase = [a.value if isinstance(a, ast.Constant) else None for a in call.args[:2]]
        if task not in tasks or phase not in PHASES:
            raise ValueError("Incorrect control or phase")
        if not labels or labels[-1] != task:
            labels.append(task)
        for a in call.args[2:7]:
            number(a, names)
        count = number(call.args[-1], {})
        if not count.is_integer() or not 1 <= count <= 90:
            raise ValueError("Bad duration")
        ticks += int(count)
        calls += 1
        instructions.append((task, phase, call.args[2:7], int(count)))
    if labels != list(tasks) or ticks > 800 or calls > 65:
        raise ValueError("Program exceeds budget or incorrect task order")
    return instructions


def delta_q(arm, q, target, angle):
    """Damped Cartesian velocity servo for the baseline only."""
    links = arm.forward(q)
    p, r = arm.pose(q)
    axes = np.array([m @ a for (_, m), a in zip(links[:7], arm.axes[:7])])
    jac = np.hstack([np.cross(axes, p - np.array([x for x, _ in links[:7]])), axes]).T
    xyz = target - p
    xyz *= min(1.0, 0.008 / max(1.0e-9, np.linalg.norm(xyz)))
    rel = rz(angle) @ r.T
    theta = np.arccos(np.clip((np.trace(rel) - 1) / 2, -1.0, 1.0))
    omega = (rel - rel.T)[[2, 0, 1], [1, 2, 0]] * 0.5
    omega *= min(np.deg2rad(5.0), theta) / max(1.0e-8, np.sin(theta))
    # Express angular error at the radius of the fingertips. Re-solve for
    # remaining joints when an axis saturates, preserving tip tracking.
    jac[3:] *= 0.045
    goal = np.r_[xyz, 0.045 * omega]
    low, high = np.clip(arm.limits[:7].T - q, -0.14, 0.14)
    free = np.ones(7, dtype=bool)
    dq = np.zeros(7)
    for _ in range(7):
        j = jac[:, free]
        dq[free] = 0.0
        dq[free] = j.T @ np.linalg.solve(j @ j.T + 0.0001 * np.eye(6), goal - jac @ dq)
        clipped = np.clip(dq, low, high)
        if (clipped == dq).all():
            break
        idx = np.argmax(abs(clipped - dq))
        dq[idx] = clipped[idx]
        free[idx] = False
    return dq


def drive(arm, q, gap, step, program):
    env = {}
    for line in program:
        p, r = arm.pose(q)
        env.update(
            zip(SENSORS, (*list(p * 1000), math.degrees(math.atan2(r[1, 0], r[0, 0])), gap * 1000))
        )
        if len(line) == 2:
            env[line[0]] = number(line[1], env)
            continue
        task, phase, args, ticks = line
        values = np.array([number(a, env) for a in args])
        if (values < [100, -415, 680, -130, 0]).any() or (values > [425, 0, 850, 130, 34]).any():
            raise ValueError("Unsafe waypoint")
        for _ in range(ticks):
            dq = delta_q(arm, q, values[:3] * 0.001, math.radians(values[3]))
            q, gap = step(np.clip(q + dq, *arm.limits[:7].T), values[4] * 0.001, task, phase)
