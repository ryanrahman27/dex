"""Launch the RGB data and training recipe from the repo root, one GPU process at a time."""

import argparse
import subprocess
import sys
from pathlib import Path

TRAIN_SEEDS = (("studio", 3812, 6013), ("night", 4843, 7322), ("field", 5925, 8401))


def commands(root):
    for style, seed, fine in TRAIN_SEEDS:
        yield ("rgb_collect", "--style", style, "--seed", seed, "--out", root / "data")
        yield (
            "rgb_collect",
            "--style",
            style,
            "--seed",
            fine,
            "--count",
            1600,
            "--frames",
            2,
            "--fine",
            "--out",
            root / "fine",
        )
    for style, seed in (("studio", 10332), ("night", 11461), ("field", 13772)):
        yield (
            "rgb_collect",
            "--style",
            style,
            "--seed",
            seed,
            "--count",
            1800,
            "--frames",
            2,
            "--rail",
            "--out",
            root / "axis",
        )
    yield ("rgb_filter", "--data", root / "data", "--fine", root / "fine", "--out", root / "pruned")
    for kind, steps in (("hand", 7200), ("survey", 5600), ("turn", 5600), ("rail", 6600)):
        extra = ("--fine", root / "axis", "--rail-schedule") if kind == "rail" else ()
        yield (
            "rgb_train",
            kind,
            "--data",
            root / "pruned",
            "--out",
            root / "weights",
            "--batch",
            96,
            "--steps",
            steps,
            *extra,
        )

    yield (
        "rgb_train",
        "rail",
        "--data",
        root / "axis",
        "--out",
        root / "weights",
        "--batch",
        96,
        "--steps",
        7200,
        "--axis",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=False)
    for program, *params in commands(args.out):
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).with_name(program + ".py")),
            *map(str, params),
        ]
        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
