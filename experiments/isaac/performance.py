"""Run a validated DJ performance on the Taku in Isaac Sim 6."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run import execute, launch

from taku_live.console_performance import local, receipt_ok


def settings(doc, seed, out, preview=False, tracks=None):
    return SimpleNamespace(
        seed=seed,
        out=out,
        performance=receipt_ok(doc),
        preview=preview,
        tracks=tracks,
        style="loft",
        rgb=True,
        booth=True,
        direct=None,
        planner=None,
        angle=0,
        level=0,
        profile="adaptive",
        recover_obstruction=True,
        weights=None,
        tasks=[m["control"] for m in doc["moves"]],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/performance"))
    parser.add_argument("--seed", type=int, default=226)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--score", type=Path)
    parser.add_argument("--tracks", nargs=2, type=Path)
    args = parser.parse_args()
    doc = json.loads(args.score.read_text()) if args.score else local()
    sim = launch()
    try:
        execute(sim, settings(doc, args.seed, args.out, args.preview, args.tracks))
    finally:
        sim.close()
