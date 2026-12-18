"""Bimanual operation of two passive decks in one PhysX scene."""

import numpy as np
from performance_arm import DeckArm
from taku import OPEN

from taku_live.console_performance import PANEL, SLIDE
from taku_live.joint_policy import rz

SIGNS = np.array([1, -1, -1, 1, -1, 1, -1])
MIRROR = np.diag([1, -1, 1])


class LeftActor:
    """Evaluate the single-arm network in its training frame, then reflect joint rates."""

    def __init__(self, actor):
        self.actor = actor
        self.reach = actor.reach

    def motion(self, q, rotation, desired, translation, ready, withdraw=False):
        delta, ok = self.actor.motion(
            SIGNS * q,
            MIRROR @ rotation @ MIRROR,
            MIRROR @ desired @ MIRROR,
            MIRROR @ translation,
            ready,
            withdraw,
        )
        return SIGNS * delta, ok


def start(arm, brain, seed):
    rng = np.random.default_rng(seed + 103)
    for _ in range(512):
        q = brain.starts[rng.integers(len(brain.starts))].astype(float)
        q += rng.uniform(-0.01, 0.01, 7)
        p, _ = arm.pose(q)
        if p[2] > 0.79 and p[1] < -0.16:
            return q
    raise ValueError("No clear starting pose")


def angles(arm, data):
    prefix = "" if arm.side == "right" else "left_"
    p, r = arm.base
    enc = []
    for i in range(7):
        p, rot = data[f"{prefix}link{i}"]
        m = r.T @ rot
        a = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
        enc.append(np.arctan2(a @ arm.axes[i], np.trace(m) - 1))
        r = rot
    gaps = [(r.T @ (data[f"{prefix}link{i}"][0] - p) - arm.offsets[i])[1] for i in (7, 8)]
    return np.array(enc), float((gaps[1] - gaps[0]) / 2)


class Hand(DeckArm):
    panel = (PANEL[0], 0.0, PANEL[2])
    raised = ("level",)

    def actuate(self, action, value):
        if self.live.preparing:
            self.live.preparing = False
            value = self.live.revise("grasp")
            self.adjust = self.live.revise
        super().actuate(action, value)
        self.adjust = None

    def send(self, dq, gap, stage):
        if self.fast and stage in ("reach", "retract", "clear"):
            p, _ = self.arm.pose(self.q)
            # Only accelerate free travel well above the control surface.
            if p[2] > self.address[2] + 0.032 and np.linalg.norm(dq) > 0.015:
                dq = dq * min(1.38, max(1.0, 0.085 / np.linalg.norm(dq)))
        super().send(dq, gap, stage)

    def reach(self, retreat=False, reacquiring=False):
        # Clear the raised cap before letting a wrist image refine the descent.
        if not retreat and not reacquiring and self.task in self.raised:
            for _ in range(80):
                p, r = self.arm.pose(self.q)
                error = self.address - p
                if np.linalg.norm(error[:2]) < 0.011:
                    break
                error[2] += 0.040
                action = self.brain.reach(np.r_[np.arcsinh(error / 0.003), 0.0])
                dq, _ = self.brain.motion(self.q, r, self.axes, action[:3] * 0.0375, False)
                self.send(dq, OPEN, "clear")
            else:
                raise ValueError("Could not clear fader")
        super().reach(retreat, reacquiring)

    def yaw_now(self):
        _, r = self.arm.pose(self.q)
        return np.arctan2(r[1, 0], r[0, 0])

    def wheel(self, goal):
        if not 0.010 < self.gap < 0.030:
            raise ValueError("Lost the spindle")
        _, r = self.arm.pose(self.q)
        yaw = self.yaw_now()
        # Rate limit the contact, including fine adjustments while audible.
        self.yaw = yaw + np.clip(goal - yaw, -0.043, 0.043)
        _, gap, _ = self.contact(0.0, self.gap, self.effort, self.width)
        dq, _ = self.brain.motion(self.q, r, rz(self.yaw), np.zeros(3), False)
        return np.clip(self.q + dq, *self.arm.limits[:7].T), float(gap)


class Duet:
    hand_type = Hand

    def __init__(self, live, arms, brain, vision, rig, step, readings, doc):
        self.live, self.rig = live, rig
        self.hands = {}
        for side, actor in zip(("right", "left"), (brain, LeftActor(brain))):
            hand = self.hand_type(arms[side], actor, vision, rig, step, *readings[side], 0, 0)
            hand.configure(doc)
            hand.fast = live.reactive
            hand.live = live
            hand.can_retry = hand.fuse_rail = True
            self.hands[side] = hand
        self.hands["left"].offsets = self.hands["right"].offsets
        self.wheel = self.assisting = False

    def select(self, side):
        self.side = side
        self.rig.arm = self.hands[side].arm
        return self.hands[side]

    def aim(self, hand):
        delta = self.live.ask("jog")
        return float(np.clip(hand.yaw_now() + delta, -0.90, 0.90))

    def align(self):
        self.assist_side = "left" if self.live.follower == "B" else "right"
        hand = self.select(self.assist_side)
        self.wheel = True
        hand.acquire("jog" + self.live.follower)
        for _ in range(7):
            delta = self.live.ask("jog")
            if abs(delta) < 0.009:
                break
            if abs(hand.yaw_now() + delta) > 0.90 and abs(hand.yaw_now()) > 0.30:
                # Extend useful wheel travel by lifting and taking a fresh neutral grip.
                hand.goal_point = hand.arm.pose(hand.q)[0]
                hand.release()
                hand.acquire(hand.part)
                delta = self.live.ask("jog")
            goal = float(np.clip(hand.yaw_now() + delta, -0.90, 0.90))
            for _ in range(27):
                q, gap = hand.wheel(goal)
                hand.q, hand.gap = hand.step(q, gap, hand.part, "nudge")
                if abs(goal - hand.yaw_now()) < 0.004:
                    break
            for _ in range(3):
                hand.send(np.zeros(7), hand.effort, "settle")
        self.goal = hand.yaw_now()

    def accompany(self):
        """Plan the other arm before advancing the shared physics clock."""
        hand = self.hands[self.assist_side]
        if self.live.reactive:
            # Avoid stalling both hands on a network round trip during the blend.
            if self.tick % 13 == 0:
                self.live.send(steering=self.live.segment)
            delta = self.live.inputs.correction(self.live.segment)
            if delta is not None:
                self.goal = float(np.clip(hand.yaw_now() + delta, -0.90, 0.90))
        elif self.tick % 13 == 0:
            self.goal = self.aim(hand)
        self.tick += 1
        q, gap = hand.wheel(self.goal)
        return np.r_[np.rad2deg(q), -gap, gap]

    def play(self, item):
        key = item["control"]
        hand = self.select("left" if key.endswith("B") else "right")
        if self.live.mode == "align":
            self.align()
        elif self.live.mode == "match":
            hand.acquire(key)
            hand.actuate("pitch", item["value"])
            for _ in range(3):
                error = self.live.ask("pitch")
                if abs(error) < 0.035:
                    break
                hand.slide(SLIDE * error / 10, 7)
            hand.release()
            self.align()
        elif self.live.mode == "ride":
            self.align()
            self.tick = 0
            self.assisting = True
            fader = self.select("right" if self.assist_side == "left" else "left")
            fader.acquire(key)
            phrase = getattr(self.live, "phrase_aware", False)
            for check in range(17 if phrase else 5):
                if self.live.ask("verify"):
                    break
                # A fixed network round trip plus six ticks can be exactly
                # one beat. Vary the hold so we can sample the bar boundary.
                hold = (4, 9, 5, 6)[check % 4] if phrase else 13
                for _ in range(hold):
                    fader.send(np.zeros(7), fader.effort, "listen")
            else:
                raise ValueError("Could not verify alignment")
            fader.actuate("cross", item["value"])
            fader.release()
            self.assisting = False
        else:
            hand.play(item)
            return
        hand = self.select(self.assist_side)
        hand.goal_point = hand.arm.pose(hand.q)[0]
        hand.release()
        self.wheel = False

    def update(self, readings):
        for side, (q, gap) in readings.items():
            hand = self.hands[side]
            hand.q, hand.gap = q, gap
        tips = [h.arm.pose(h.q)[0] for h in self.hands.values()]
        distance = float(np.linalg.norm(tips[1] - tips[0]))
        if distance < 0.09:
            raise ValueError("Grippers too close")
        return {
            "arm": self.side,
            "nudge": self.wheel,
            "both": self.assisting,
            "separation": distance,
            "joints": {k: [q.tolist(), gap] for k, (q, gap) in readings.items()},
        }
