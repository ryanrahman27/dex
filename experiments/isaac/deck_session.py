"""Test the two-arm controller on the licensed 120 to 128 BPM pair without API calls."""

import threading
from pathlib import Path

from experiments.isaac.performance_sound import decode
from taku_live.console_booth import arguments, command
from taku_live.console_live import RECORDS, WORKER
from taku_live.console_performance import step
from taku_live.console_session import perform


def main():
    p = arguments()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    cmd = command(args, WORKER)
    if not cmd:
        p.error("Select --vm or --isaac-python")
    args.out.mkdir(parents=True, exist_ok=False)

    def emit(item):
        if "pcm" not in item or round(item["meters"]["t"] * 20) % 100 == 0:
            print(item.get("stage"), item.get("skill"), item.get("meters"), flush=True)

    perform(
        cmd,
        [decode(f) for f in RECORDS],
        args.out,
        emit,
        threading.Event(),
        manual=[
            step("playB"),
            step("matchB"),
            step("cross", 40),
            step("filterA", 24),
            step("cross", 100),
            step("cueA"),
        ],
        reactive=True,
        sensory=True,
        seed=args.seed,
        tail=5,
        demo_tracks=True,
    )


if __name__ == "__main__":
    main()
