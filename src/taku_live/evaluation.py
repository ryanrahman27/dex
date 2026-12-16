"""A scripted caller grades the same validated atomic requests as the dashboard."""

from .runtime import BUNDLED, Rejected, Runtime
from .scene import COLORS


def instructions(reverse=False):
    return dict(zip(COLORS, ["right", "right", "left"] if reverse else ["left", "left", "right"]))


def sort(rt, reverse=False):
    goals = instructions(reverse)
    calls = []
    for obj, bin_id in goals.items():
        for skill, target in (("pick", obj), ("place", bin_id)):
            try:
                event = rt.execute(skill, target)
            except Rejected as exc:
                event = {"status": "REJECTED", "reason": str(exc)}
            calls.append([skill, target, event["status"], event["reason"]])
            if event["status"] != "SUCCEEDED":
                return {"success": False, "calls": calls, "locations": rt.state()["locations"]}
    locations = rt.state()["locations"]
    return {"success": locations == goals, "calls": calls, "locations": locations}


def recovery(rt):
    def interfere(runtime):
        if runtime.active.ticks == 8:
            runtime.perturb("blue")

    failure = rt.execute("pick", "blue", interfere)
    for _ in range(60):
        rt.tick()
    retry, place = {}, {}
    try:
        retry = rt.execute("pick", "blue")
        if retry["status"] == "SUCCEEDED":
            place = rt.execute("place", "right")
    except Rejected as exc:
        return {"detected": failure["reason"], "rejected": str(exc), "success": False}
    return {
        "detected": failure["reason"],
        "retry": retry["status"],
        "place": place.get("status"),
        "success": failure["reason"] == "TARGET_MOVED"
        and place.get("status") == "SUCCEEDED"
        and rt.world.location("blue") == "right",
    }


def evaluate(start=10000, count=5, checkpoints=BUNDLED):
    rt = Runtime(start, checkpoints)
    report = {
        "backend": rt.backend,
        "engine": rt.state()["engine"],
        "caller": "scripted",
        "mode": "sim-state-assisted",
        "sorting": [],
        "recovery": [],
    }
    for seed in range(start, start + count):
        for reverse in (False, True):
            rt.world.reset(seed)
            started = rt.world.d.time
            result = sort(rt, reverse)
            report["sorting"].append(
                {
                    "seed": seed,
                    "reverse": reverse,
                    "duration_s": round(rt.world.d.time - started, 3),
                    **result,
                }
            )
        rt.world.reset(seed)
        report["recovery"].append({"seed": seed, **recovery(rt)})
    return report
