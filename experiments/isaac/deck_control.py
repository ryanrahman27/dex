"""Control from a single RGB survey, wrist RGB, joint and finger encoders."""

import time

import numpy as np
from duet import Duet, Hand

from dex.console_performance import SLIDE
from dex.joint_policy import rz


class SurveyHand(Hand):
    raised = ("level", "dial")
    recoverable = ("level", "dial")

    def configure(self, observation):
        self.targets, self.heading_estimate, self.offsets = observation
        self.bpm = 120.0  # unused for goal-driven slides
        self.origins = self.offsets.copy()

    def acquire(self, part):
        self.prepare(part)
        self.can_retry = True
        if part not in self.targets:
            raise ValueError("Control unavailable in survey")
        xyz, confidence = self.targets[part]
        if confidence < 0.65 or not np.isfinite(xyz).all():
            raise ValueError(f"Uncertain RGB target: {part}")
        self.heading = self.heading_estimate
        self.axes = rz(self.heading)
        self.goal_point = np.array(xyz, dtype=float).copy()
        self.goal_point[2] += 0.050 if self.task == "key" else 0.025
        if part in self.offsets:
            self.goal_point += self.axes[:, 1] * (self.offsets[part] - self.origins[part])
        print("SURVEY", part, round(confidence, 3), self.goal_point.round(4), flush=True)
        self.approach()

    def actuate(self, action, value):
        if self.task == "key":
            # Stop at encoder resistance, then retrace the measured travel.
            start = self.arm.pose(self.q)[0][2]
            self.translate(2, -0.031, "press")
            self.translate(2, start - self.arm.pose(self.q)[0][2], "lift")
        else:
            super().actuate(action, value)

    def rotate(self, adjust=None):
        # The turn policy already forms an absolute wrist yaw. The panel's
        # estimated heading belongs in the dial reading, not a second rotation.
        self.axes = np.eye(3)
        super().rotate(adjust)
        self.yaw = self.yaw_now() - self.heading
        self.axes = rz(self.heading)

    def slide(self, amount, ticks=None):
        """Learned encoder feedback with an optional acoustic speed limit."""
        axis = self.axes[:, 1]
        start = self.arm.pose(self.q)[0]
        crossing = self.part == "cross"
        phase = "blend" if crossing else "pitch"
        pace = getattr(self.live, "blend_pace", None) if crossing else None
        started = time.monotonic()
        settled = 0
        for _ in range(720 if pace else 240):
            p, r = self.arm.pose(self.q)
            if self.adjust:
                value = self.adjust(phase)
                goal = SLIDE * (value / 50 - 1 if crossing else value / 10)
                amount = goal - self.offsets[self.part]
            position = (p - start) @ axis
            error = amount - position
            # At a full cut, seat the slider against its end stop. Allow a
            # small amount of compliance for survey error, never on a blend.
            if crossing and getattr(self.live, "bass_swap", False):
                target = self.offsets[self.part] + amount
                if abs(target) >= SLIDE - 1e-7:
                    error += np.sign(target) * 0.0022
            delta, jaw, _ = self.contact(error, self.gap, self.effort, self.width)
            # Saturate free-motion velocities at safe in-contact speeds.
            limit = 0.005 if crossing else 0.003
            if pace and abs(error) > 0.0007:
                limit = pace.limit(position, time.monotonic() - started)
            dq, _ = self.brain.motion(
                self.q, r, self.axes, axis * np.clip(5 * delta, -limit, limit), False
            )
            self.send(dq, jaw, phase)
            if not 0.008 < self.gap < 0.031:
                raise ValueError("Lost slider")
            settled = settled + 1 if abs(error) < 0.0007 else 0
            if settled >= 4:
                break
        else:
            raise ValueError("Slider did not settle")
        self.goal_point = self.arm.pose(self.q)[0]
        self.offsets[self.part] = float(
            np.clip(self.offsets[self.part] + (self.goal_point - start) @ axis, -SLIDE, SLIDE)
        )

    def release(self):
        super().release()
        p, _ = self.arm.pose(self.q)
        if self.gap < 0.029 or p[2] < self.address[2] + 0.030:
            raise ValueError("Encoder release check failed")


class SurveyDuet(Duet):
    hand_type = SurveyHand

    paired_target = None

    def accompany(self):
        if self.paired_target is not None:
            return self.paired_target
        return super().accompany()

    def play(self, item):
        if item["control"] != "bassSwap":
            super().play(item)
            if item["control"] == "cross" and self.live.bass_swap and self.live.follower == "B":
                # At the B endpoint, a stationary right wrist can block the left
                # forearm's path from the wheel to a pad. Both hands have lifted.
                # Use the encoder estimate of fader travel to withdraw over the
                # middle of the rail. Keep the same learned reach and target guard.
                hand = self.hands["right"]
                offset = hand.offsets["cross"]
                if offset > SLIDE / 4:
                    self.select("right")
                    hand.goal_point = hand.goal_point - hand.axes[:, 1] * offset
                    hand.reach(retreat=True)
            return
        # Reject a cramped arrangement from the RGB survey before committing
        # the first hand. The motor guard separately checks each joint target.
        survey = self.hands["right"].targets
        lateral = rz(self.hands["right"].heading_estimate)[:, 1]
        spacing = (survey["filterB"][0] - survey["filterA"][0]) @ lateral
        if not np.isfinite(spacing) or spacing < 0.185:
            raise ValueError("Insufficient room for the two filter housings")
        # Use both real dial grips. Leave the passive fader where Astra put it.
        for side, deck in (("right", "A"), ("left", "B")):
            hand = self.select(side)
            hand.acquire("filter" + deck)
            hand.axes = np.eye(3)
        a, b = self.hands["right"], self.hands["left"]
        a.goal, b.goal = np.deg2rad(item["value"]), 0.0
        turns = {"right": a.turn_actions(max_step=0.045), "left": b.turn_actions(max_step=0.055)}
        self.select("right")
        for check in range(14):
            if self.live.ask("swap"):
                break
            for _ in range((3, 8, 4, 6)[check % 4]):
                a.send(np.zeros(7), a.effort, "listen")
        else:
            raise ValueError("Lost the beat before the bass swap")
        self.assisting = True
        while turns:
            commands = {}
            for side in ("left", "right"):
                hand = self.select(side)
                if not 0.009 < hand.gap < 0.031:
                    raise ValueError("Lost filter grip")
                command = next(turns[side], None) if side in turns else None
                if command is None:
                    turns.pop(side, None)
                    command = (np.zeros(7), hand.effort)
                commands[side] = command
            dq, jaw = commands["left"]
            q = np.clip(b.q + dq, *b.arm.limits[:7].T)
            self.paired_target = np.r_[np.rad2deg(q), -jaw, jaw]
            a.send(*commands["right"], "swap")
        self.assisting = False
        self.paired_target = None
        for side in ("left", "right"):
            hand = self.select(side)
            hand.yaw = hand.yaw_now() - hand.heading
            hand.axes = rz(hand.heading)
            hand.release()
