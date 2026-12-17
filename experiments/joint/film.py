"""Generate the joint-policy film from live simulation, with the old solver disabled."""

import argparse
import json
from pathlib import Path

from evaluate import forbidden

from taku_live.arm_kinematics import VerticalArm
from taku_live.arm_media import Film
from taku_live.joint_dial import JointTrial
from taku_live.joint_policy import DIRECT, Actor
from taku_live.joint_scene import Station


def render(args):
    VerticalArm.solve = forbidden
    actor = Actor(args.weights)
    cases = [
        ("graphite", 1134, {}),
        ("nickel", 4021, {"start": -73, "goal": 79}),
        ("ceramic", 4044, {"start": -42, "goal": 27, "kick": True}),
    ]
    with Film(args.out) as video:
        for i, (design, seed, options) in enumerate(cases):
            with Station(design) as b:
                t = JointTrial(b, actor, seed, noise=8, **options)
                result = video.clip(b, t, i + 1)
                print(json.dumps(result), flush=True)
                if not result["passed"]:
                    raise RuntimeError("Failed demo trial")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=DIRECT)
    p.add_argument("--out", type=Path, default=Path("runs/joint/taku-joint.mp4"))
    render(p.parse_args())
