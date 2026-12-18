"""Offline physical test. Fixed requests isolate manipulation from the conductor."""

import argparse
import json
import traceback
from pathlib import Path

from performance import execute, launch, settings

from taku_live.console_performance import local, step


class Trial:
    reactive = sensory = True
    started = preparing = False
    mode = "solo"

    def ready(self, survey):
        self.started = True

    def moves(self):
        items = [
            step("playB"),
            step("pitchB", -6.25),
            step("filterA", 24),
            step("cross", 40),
            step("cross", 100),
            step("cueA"),
        ]
        for self.segment, item in enumerate(items):
            yield item

    def observe(self, *args):
        pass

    def complete(self, *args):
        pass


def run(app, seed, out, ablation):
    path = out / str(seed)
    path.mkdir(parents=True, exist_ok=False)
    args = settings(local(), seed, path)
    args.live = Trial()
    args.ablation = ablation
    try:
        execute(app, args)
    except (ValueError, RuntimeError) as exc:
        traceback.print_exc()
        (path / "error.txt").write_text(str(exc))
    score = path / "score.json"
    result = json.loads(score.read_text()) if score.exists() else {"checks": []}
    result.update(seed=seed, ablation=ablation)
    result["passed"] = bool(
        result.get("passed") and len(result["checks"]) == 6 and not (path / "error.txt").exists()
    )
    (path / "trial.json").write_text(json.dumps(result, indent=2))
    print("OFFLINE", seed, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--ablation", choices=["rgb", "dark_noise", "blank"], default="rgb")
    args = parser.parse_args()
    app = launch()
    try:
        import omni.usd

        for i in range(args.count):
            if i:
                omni.usd.get_context().new_stage()
                for _ in range(4):
                    app.update()
            run(app, args.seed + i, args.out, args.ablation)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
