"""Log complete physical outcomes, with a guard against invoking the old solver."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from taku_live.arm_kinematics import VerticalArm
from taku_live.arm_scene import DESIGNS
from taku_live.joint_dial import JointTrial
from taku_live.joint_policy import DIRECT, Actor
from taku_live.joint_scene import Station


def forbidden(*args, **kwargs):
    raise AssertionError("The direct actor may not call the reference solver")


class FrozenCenter(JointTrial):
    """Keep camera sampling and the angle reader, but discard center corrections."""

    def refine(self, tracking=False):
        for _ in range(1 if tracking else 3):
            self.observe()
        self.row["refined_mm"] = self.distance(self.face.grasp)


def slide(t):
    """Move the support externally before descent. No displacement signal goes to the actor."""
    if t.motor.t != 8:
        return
    direction = np.random.default_rng(t.row["seed"] + 36501).uniform(-np.pi, np.pi)
    shift = np.array([np.cos(direction), np.sin(direction)]) * 0.005
    t.b.m.body("panel").pos[:2] += shift
    t.b.m.geom("stand").pos[:2] += shift
    mj.mj_forward(t.b.m, t.b.d)
    t.row["slide_mm"] = (shift * 1000).round(3).tolist()


def evaluate(a):
    VerticalArm.solve = forbidden
    trial = FrozenCenter if a.freeze_center else JointTrial
    actor = Actor(a.weights)
    a.out.mkdir(parents=True, exist_ok=True)
    with Station(a.design) as b, (a.out / f"{a.design}-{a.seed}.jsonl").open("w") as f:
        for s in range(a.seed, a.seed + a.count):
            start, goal = None, a.goal
            if a.long:
                sign = (-1) ** s
                start = sign * (56 + s % 32)
                goal = -sign * (54 + s % 35)
            try:
                t = trial(
                    b,
                    actor,
                    s,
                    goal=goal,
                    start=start,
                    kick=a.kick,
                    noise=a.noise,
                    blind=a.blind,
                    frame=slide if a.slide else None,
                )
                r = t.run()
            except ValueError as e:
                r = {
                    "seed": s,
                    "design": a.design,
                    "passed": False,
                    "failure": str(e),
                    "stage": "setup",
                }
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(
                s,
                *[
                    r.get(k)
                    for k in [
                        "passed",
                        "view",
                        "survey_mm",
                        "refined_mm",
                        "approach_mm",
                        "cycles",
                        "error",
                        "read_mae",
                        "bilateral_ms",
                        "obstructions",
                        "steps",
                        "failure",
                    ]
                ],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("design", choices=DESIGNS)
    p.add_argument("--out", type=Path, default=Path("runs/results"))
    p.add_argument("--weights", type=Path, default=DIRECT)
    p.add_argument("--seed", type=int, default=1130)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--noise", type=float, default=8)
    p.add_argument("--kick", action="store_true")
    p.add_argument("--slide", action="store_true")
    p.add_argument("--freeze-center", action="store_true", help="Disable palm center corrections")
    p.add_argument("--blind", choices=["survey", "palm"], default="")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--long", action="store_true")
    group.add_argument("--goal", type=float)
    evaluate(p.parse_args())
