"""Replay full simulated Taku turns at 0.8× with the original visual policy."""

import json
from pathlib import Path

from taku_live.arm_dial import Eyes, Trial
from taku_live.arm_media import Film
from taku_live.arm_scene import Bench

if __name__ == "__main__":
    eyes = Eyes()
    cases = [
        ("graphite", 3011, {}),
        ("nickel", 4021, {"start": -73.0, "goal": 79.0}),
        ("ceramic", 4044, {"kick": True}),
    ]
    with Film(Path("runs/arm/taku-dial.mp4")) as video:
        for i, (design, seed, options) in enumerate(cases):
            with Bench(design) as b:
                t = Trial(b, eyes, seed, noise=8, **options)
                result = video.clip(b, t, i + 1)
                print(json.dumps(result), flush=True)
