"""Audit logged trial outcomes and compare like-for-like scenes across transfer reports."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def grade(row):
    """Reconcile the outcome with recorded measurements, without rerunning physics."""
    steps = row["steps"]
    if len(steps) != (3 if row["case"] == "chain" else 1):
        return False
    if len({s["target"] for s in steps}) != len(steps):
        return False
    for step in steps:
        if step["pick"] != "SUCCESS" or step["held"] != step["target"] or step["lift_mm"] < 60:
            return False
        if row["case"] == "combined" and "push" not in step:
            return False
        if row["case"] in ("combined", "moving", "redirect"):
            expected = 52 if row["case"] == "redirect" else 54
            if abs(step.get("slide_mm", 0)) != expected:
                return False
        if row["case"] == "blocked":
            # The live grader also checks the post-refusal grasp. Older reports
            # only store the pre-placement grasp and the overall result.
            return (
                step["place"] == "NO_VISIBLE_SLOT"
                and step["retained"]
                and step.get("held_after", step["held"]) == step["target"]
                and row["success"]
            )
        if step["place"] != "SUCCESS" or not step["contained"] or not step["retained"]:
            return False
    return True


def read(path):
    report = json.loads(path.read_text())
    rows = {}
    for row in report["trials"]:
        key = row["case"], row["profile"], row["seed"]
        if key in rows:
            raise ValueError(f"Duplicate case {key} in {path}")
        if grade(row) != row["success"]:
            raise ValueError(f"Grade mismatch for {key} in {path}")
        rows[key] = row
    return report, rows


def summarize(path, reference=None):
    report, rows = read(path)
    paired = {}
    if reference:
        other, paired = read(reference)
        if (
            report["engine"] != other["engine"]
            or report["sha256"]["pick"] != other["sha256"]["pick"]
            or report["sha256"]["recovery"] != other["sha256"]["recovery"]
        ):
            raise ValueError("Paired placement comparisons need the same engine and picker")
        if not paired or not set(paired) <= set(rows):
            raise ValueError("The first report must include every comparison scenario")
    groups = defaultdict(list)
    for key in paired or rows:
        row = rows[key]
        if paired:
            for left, right in zip(row["steps"], paired[key]["steps"]):
                if any(left[field] != right[field] for field in ("target", "tray")):
                    raise ValueError(f"Different requests for {key}")
        groups[key[0]].append(key)
    for label, keys in groups.items():
        passes = sum(rows[k]["success"] for k in keys)
        steps = [s for k in keys for s in rows[k]["steps"]]
        false_claims = sum(
            s.get("place") == "SUCCESS" and not (s["contained"] and s["retained"]) for s in steps
        )
        errors = [s["slot_error_mm"] for s in steps if "slot_error_mm" in s and s["contained"]]
        fields = [label, f"{passes}/{len(keys)}", f"false placements={false_claims}"]
        if errors:
            fields.append(f"median landing error={median(errors):.2f} mm")
        if paired:
            gains = sum(rows[k]["success"] and not paired[k]["success"] for k in keys)
            losses = sum(paired[k]["success"] and not rows[k]["success"] for k in keys)
            fields.append(
                f"comparison={sum(paired[k]['success'] for k in keys)}/{len(keys)} gains={gains} losses={losses}"
            )
        print("  ".join(fields))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--compare", type=Path, help="Compare against this subset of matching trials")
    args = p.parse_args()
    summarize(args.report, args.compare)
