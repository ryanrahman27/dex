"""Replay the published test conditions with a new policy or the released weights."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKPOINTS = ROOT / "src/taku_live/checkpoints/rotary"


def command(name, row, args):
    studio = row["lens"] == "studio"
    cmd = [
        sys.executable,
        str(HERE / "evaluate.py"),
        "--out",
        str(args.out / name),
        "--count",
        "8" if studio else "128",
        "--episodes",
        "1" if studio else "4",
        "--lens",
        row["lens"],
        "--weights",
        str(args.weights),
    ]
    for flag, key in (
        ("seed", "seed"),
        ("radius", "radius"),
        ("mu", "friction"),
        ("noise", "noise"),
        ("pixels", "pixels"),
        ("kick", "kick_rad_s"),
        ("spp", "spp"),
    ):
        if key in row:
            cmd.extend(["--" + flag, str(row[key])])
    if not studio:
        cmd.extend(["--style", str(row["style"])])
    if row.get("locator"):
        cmd.extend(["--locator", str(args.wide if row.get("wide") else args.locator)])
    if "offset_mm" in row:
        cmd.extend(["--offset-mm", *map(str, row["offset_mm"])])
    if row.get("warm"):
        cmd.append("--warm")
    if row["blind"]:
        cmd.append("--blind")
    if studio or "kick_rad_s" in row:
        cmd.append("--record")
    return cmd


def main():
    defaults = json.loads((ROOT / "benchmarks/rotary/isaac.json").read_text())["runs"]
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", help="Case names from the published manifest. Omit for all.")
    p.add_argument("--out", type=Path, default=Path("runs/check"))
    p.add_argument("--weights", type=Path, default=CHECKPOINTS / "weights.npz")
    p.add_argument("--locator", type=Path, default=HERE / "locator.npz")
    p.add_argument("--wide", type=Path, default=CHECKPOINTS / "locator.npz")
    a = p.parse_args()
    results = {}
    for name in a.runs or defaults:
        if name not in defaults:
            p.error("Unknown case " + name)
        subprocess.run(command(name, defaults[name], a), check=True)
        results[name] = json.loads((a.out / name / "results.json").read_text())
        (a.out / "scores.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
