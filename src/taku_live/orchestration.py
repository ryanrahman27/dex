"""Exclusive task-level ownership above the unchanged skill and physics layers."""

from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .planner import Planner, PlanningError
from .runtime import SKILLS, Rejected, Request, Runtime
from .scene import BINS, COLORS, TABLE

Mode = Literal["manual", "openai", "skydive"]
ACTIVE = {"observing", "planning", "executing"}


class Command(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    generation: int = Field(ge=0)


class Switch(Command):
    mode: Mode


class Goal(Command):
    goal: str = Field(min_length=1, max_length=600)


class Orchestrator:
    """All mutations share the runtime lock. Network calls never hold it."""

    def __init__(
        self,
        rt: Runtime,
        mode: Mode = "manual",
        planner: Planner | None = None,
        max_decisions=12,
        vision=False,
    ):
        if mode == "openai" and planner is None:
            raise ValueError("OpenAI mode requires a planner")
        self.rt = rt
        self.planner = planner
        self.mode = mode
        self.max_decisions = max_decisions
        self.vision = rt.vision or vision
        self.generation = 0
        self.status = "idle"
        self.goal = ""
        self.goals = None
        self.calls = 0
        self.reason = None
        self.execution = None
        self.outcomes = []
        self.ready_at = 0.0
        with rt.lock:
            self.event("CONTROL")

    def event(self, status, reason=None, **extra):
        self.rt.emit(
            status,
            reason,
            controller=self.mode,
            generation=self.generation,
            decisions=self.calls,
            **extra,
        )

    def state(self):
        with self.rt.lock:
            return {
                "mode": self.mode,
                "generation": self.generation,
                "status": self.status,
                "goal": self.goal,
                "goals": self.goals,
                "reason": self.reason,
                "calls": self.calls,
                "limit": self.max_decisions,
                "vision": self.vision,
                "model": self.planner.model if self.planner else None,
            }

    def check(self, command):
        if command.generation != self.generation:
            raise Rejected("STALE_CONTROLLER")

    def invalidate(self):
        self.generation += 1
        if self.rt.active:
            self.rt.cancel(self.rt.active.id)
        self.execution = None
        self.rt.revision += 1

    def switch(self, command: Switch):
        with self.rt.lock:
            self.check(command)
            if command.mode == "openai" and not self.planner:
                raise Rejected("API_DISABLED")
            if self.mode != command.mode:
                self.invalidate()
                self.mode = command.mode
                self.status = "idle"
                self.reason = self.goals = None
                self.calls = 0
                self.goal = ""
                self.outcomes = []
                self.event("CONTROL")
            return self.state()

    def start(self, command: Goal):
        with self.rt.lock:
            self.check(command)
            if self.mode != "openai":
                raise Rejected("API_DISABLED")
            if not command.goal.strip():
                raise Rejected("EMPTY_GOAL")
            replacing = self.status in ACTIVE
            self.invalidate()
            self.goal = command.goal.strip()
            self.reason = self.goals = None
            self.status = "observing"
            self.ready_at = monotonic() + (0.3 if replacing else 0.0)
            self.calls = 0
            self.outcomes = []
            self.event(
                "REVISED" if replacing else "STARTED",
                model=self.planner.model,
                vision=self.vision,
                limit=self.max_decisions,
            )
            return self.state()

    def stop(self, command: Command):
        with self.rt.lock:
            self.check(command)
            if self.mode != "openai" or self.status not in ACTIVE:
                raise Rejected("NO_ACTIVE_MISSION")
            self.invalidate()
            self.end("stopped", "USER_HOLD")
            return self.state()

    def manual(self, req):
        with self.rt.lock:
            if self.mode == "openai":
                raise Rejected("AGENT_OWNS_CONTROL")
            return self.rt.submit(req)

    def cancel(self, execution_id):
        with self.rt.lock:
            if self.mode == "openai":
                if not self.rt.active or execution_id != self.rt.active.id:
                    raise Rejected("STALE_EXECUTION")
                return self.stop(Command(generation=self.generation))
            return self.rt.cancel(execution_id)

    def end(self, status, reason=None):
        self.status = status
        self.reason = reason
        self.execution = None
        self.event(status.upper(), reason, goals=self.goals)

    def observe(self):
        observation = {
            "goal": self.goal,
            "locked_goals": self.goals,
            "recent_results": self.outcomes[-6:],
        }
        if not self.vision:
            state = self.rt.state()
            observation.update({k: state[k] for k in ("locations", "held", "available")})
        return observation

    def satisfied(self, obs):
        if self.vision or not self.goals:
            return False
        if not all(obs["locations"][n] == dest for n, dest in self.goals.items() if dest != "skip"):
            return False
        held = obs["held"]
        if held:
            return self.goals[held] == "gripper" and self.rt.world.pos(held)[2] > TABLE + 0.065
        return True

    def accept(self, decision, obs, revision):
        if decision.action == "blocked":
            return self.end("blocked", decision.reason)
        goals = decision.goals
        if not goals or set(goals) != set(COLORS) or all(d == "skip" for d in goals.values()):
            return self.end("blocked", "INVALID_GOALS")
        if self.goals and self.goals != goals:
            return self.end("blocked", "GOALS_CHANGED")
        destinations = list(goals.values())
        if (
            any(dest not in (*BINS, "skip", "gripper") for dest in destinations)
            or destinations.count("gripper") > 1
            or any(destinations.count(b) > 2 for b in BINS)
        ):
            return self.end("blocked", "IMPOSSIBLE_GOALS")
        self.goals = dict(goals)
        if self.satisfied(obs):
            return self.end("completed")
        action, target = decision.action, decision.target
        if action == "done":
            if self.vision:
                # A planner claim is distinct from an independently graded success.
                return self.end("reported")
            return self.end("blocked", "GOAL_UNVERIFIED")
        allowed = SKILLS if self.vision else obs["available"]
        if target not in allowed.get(action, []):
            return self.end("blocked", "UNAVAILABLE_ACTION")
        if action == "pick" and (
            goals[target] == "skip"
            or (not self.vision and goals[target] == obs["locations"][target])
        ):
            return self.end("blocked", "UNRELATED_PICK")
        if action == "place" and (
            target not in goals.values() if self.vision else goals.get(obs["held"]) != target
        ):
            return self.end("blocked", "WRONG_DESTINATION")
        if (
            sum(
                x["status"] == "FAILED" and x["skill"] == action and x["target"] == target
                for x in self.outcomes
            )
            >= 2
        ):
            return self.end("blocked", "RETRY_LIMIT")
        receipt = self.rt.submit(
            Request(
                request_id=uuid4().hex,
                expected_scene_revision=revision,
                skill=action,
                target=target,
            )
        )
        self.execution = receipt["execution_id"]
        self.status = "executing"

    def collect(self):
        event = next(
            (e for e in reversed(self.rt.history) if e["execution_id"] == self.execution), None
        )
        if not event or event["status"] not in ("SUCCEEDED", "FAILED"):
            self.end("stopped", "INTERRUPTED")
            return
        self.outcomes.append({key: event[key] for key in ("skill", "target", "status", "reason")})
        self.execution = None
        self.status = "observing"
        if event["status"] == "FAILED":
            self.ready_at = monotonic() + 0.5

    def advance(self, frame=None):
        """Run at most one model turn. A late reply cannot acquire the robot."""
        rt = self.rt
        with rt.lock:
            if self.mode != "openai" or rt.active or self.status not in ("observing", "executing"):
                return
            if self.status == "executing":
                self.collect()
            if self.status != "observing" or monotonic() < self.ready_at:
                return
            obs = self.observe()
            if self.satisfied(obs):
                return self.end("completed")
            if self.calls >= self.max_decisions:
                return self.end("blocked", "DECISION_LIMIT")
            generation, revision, stamp = self.generation, rt.revision, rt.world.d.time
            self.status = "planning"
        try:
            image = frame(stamp) if self.vision and frame else None
            if self.vision and not image:
                raise PlanningError("CAMERA_UNAVAILABLE")
            with rt.lock:
                if generation != self.generation:
                    return
                if revision != rt.revision:
                    self.status = "observing"
                    return
                self.calls += 1
            started = monotonic()
            decision = self.planner.decide(obs, image)
            with rt.lock:
                if generation != self.generation:
                    return
                if revision != rt.revision or rt.active or obs != self.observe():
                    self.status = "observing"
                    self.event("DISCARDED", "SCENE_CHANGED")
                    return
                self.event(
                    "DECIDED",
                    action=decision.action,
                    target=decision.target,
                    latency_ms=round(1000 * (monotonic() - started)),
                    goals=decision.goals,
                )
                self.accept(decision, obs, revision)
        except (PlanningError, Rejected) as exc:
            with rt.lock:
                if generation == self.generation:
                    self.end("error", str(exc))
        except Exception:  # noqa: BLE001 - never forward raw provider exceptions to the UI
            with rt.lock:
                if generation == self.generation:
                    self.end("error", "PLANNER_ERROR")

    def run(self, stop, frame):
        while not stop.wait(0.05):
            self.advance(frame)

    def shutdown(self):
        with self.rt.lock:
            self.invalidate()
            if self.status in ACTIVE:
                self.end("stopped", "SHUTDOWN")
