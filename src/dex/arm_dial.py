"""Run the two visual servo stages and the frozen dial PPO policy on a full arm."""

import math

import numpy as np

from .arm_kinematics import rz
from .arm_scene import CAM_Z, FACE_Z, GRASP_Z, OPEN, TAN, Motor, finish, sample, survey_xy
from .rotary import WEIGHTS, Locator, Rotary


def wrap(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


class Eyes:
    def __init__(self):
        self.wide = Locator(WEIGHTS.with_name("survey.npz"))
        self.palm = Locator(WEIGHTS.with_name("palm.npz"))
        self.policy = Rotary()

    def find(self, rgb):
        mono = rgb.mean(-1, dtype=np.float32) / 255
        if mono.std() < 0.025:
            raise ValueError("no survey image")
        point = self.wide(mono.reshape(96, 2, 96, 2).mean((1, 3)))
        return survey_xy(point / 96)

    def refine(self, rgb, xyz, yaw):
        mono = rgb.mean(-1, dtype=np.float32) / 255
        if mono.std() < 0.025:
            raise ValueError("no palm image")
        offset = self.palm(mono) * [1.0, -1.0] * (2 * TAN * (xyz[2] + CAM_Z - FACE_Z) / 96)
        return xyz[:2] + rz(yaw)[:2, :2] @ offset

    def angle(self, rgb, xyz, rot, xy):
        # Project the estimated, stationary center through hand FK. In the
        # rotating palm image compensate the camera yaw with the joint encoders.
        rel = rot.T @ (np.r_[xy, FACE_Z] - xyz)
        depth = CAM_Z - rel[2]
        shift = rel[:2] * [1, -1] * 48 / (TAN * depth)
        if np.linalg.norm(shift) > 17:
            raise ValueError("lost the dial")
        estimate = self.policy.read(rgb, shift, 0.0385 / (TAN * depth))
        return float(wrap(estimate + np.arctan2(rot[1, 0], rot[0, 0])))


class Trial:
    def __init__(
        self, b, eyes, seed, goal=None, start=None, noise=5, blind="", frame=None, kick=False
    ):
        xy, p, yaw, theta, target = sample(seed)
        if start is not None:
            theta = start
        if goal is not None:
            target = goal
        self.goal = math.radians(target)
        self.kick = kick
        self.cycle = 0
        self.point = None
        self.local = None
        self.eyes = eyes
        self.b = b
        self.frame = frame
        self.rng = np.random.default_rng(seed + 1337)
        self.noise = noise
        self.blind = blind
        self.xy = None
        self.yaw = yaw
        self.estimate = None
        self.eye = None
        self.row = {
            "seed": seed,
            "design": b.design,
            "goal": round(target, 3),
            "start": round(theta, 3),
            "approach_mm": None,
            "survey_mm": None,
            "refined_mm": None,
            "grasp_ticks": 0,
            "passed": False,
            "xy": xy.round(5).tolist(),
            "home_yaw": round(float(yaw), 4),
        }
        finish(b.m, seed)
        requested = p.copy()
        # Project a sampled start into the arm's reachable height envelope
        # without changing its lateral pose or looking at the target.
        while True:
            try:
                b.initialize(xy, math.radians(theta), p, yaw)
                break
            except ValueError:
                if p[2] < 0.741:
                    raise
                p[2] -= 0.008
        self.row.update(requested_z=round(float(requested[2]), 5), home=p.round(5).tolist())
        self.xyz = p
        self.motor = Motor(b, self.contact_sample)
        self.bilateral = 0
        self.travel = 0.0
        self.err = []
        self.stage = "search"
        self.eyes.policy.reset()
        self.unsafe = 0
        self.peak = 0.0

    def snap(self, cam):
        rgb = self.b.image(cam)
        if self.blind == cam:
            rgb.fill(0)
        if self.noise:
            rgb = np.clip(rgb + self.rng.normal(0, self.noise, rgb.shape), 0, 255).astype(np.uint8)
        self.eye = rgb
        self.camera = cam
        return rgb

    def contact_sample(self):
        b = self.b
        touched = set()
        for c in b.d.contact:
            ids = set(b.m.geom_bodyid[c.geom])
            self.peak = max(self.peak, -float(c.dist))
            if b.dial in ids and ids.intersection(b.pads):
                if c.efc_address >= 0 and b.d.efc_force[c.efc_address] > 0.01:
                    touched.update(ids.intersection(b.pads))
            else:
                self.unsafe += 1
        if self.stage == "turn" and len(touched) == 2:
            self.bilateral += 1
            self.travel += float(b.d.joint("dial").qvel[0]) * 0.001

    def log(self):
        # Metrics and spectator frames are write-only to the controller.
        if self.b.contacts() == 2 and self.stage == "turn":
            self.row["grasp_ticks"] += 1
        if self.frame:
            self.frame(self)

    def move(self, stage, dest, yaw, ticks):
        self.stage = stage
        x0, y0 = self.xyz, self.yaw
        for i in range(ticks):
            u = (i + 1) / ticks
            u = u * u * (3 - 2 * u)
            self.xyz = x0 + u * (dest - x0)
            self.yaw = y0 + u * (yaw - y0)
            self.motor.step(self.xyz, self.yaw, OPEN)
            self.log()

    def read(self):
        xyz, yaw, gap = self.b.sensors()
        rot = self.b.arm.pose(self.b.d.qpos[self.b.arm.q])[1]
        self.estimate = self.eyes.angle(self.snap("palm"), xyz, rot, self.xy)
        self.err.append(abs(wrap(self.estimate - self.b.d.joint("dial").qpos[0])))
        return yaw, gap

    def act(self):
        b = self.b
        self.xy = self.eyes.find(self.snap("survey"))
        self.point = self.xy.copy()
        self.row["survey_mm"] = self.distance(self.xy)
        self.log()
        hover = np.r_[self.xy, 0.732]
        ticks = max(24, math.ceil(np.linalg.norm(hover - self.xyz) / 0.008))
        self.move("approach", hover, 0.0, ticks)
        self.move("settle", hover, 0.0, 5)
        for h in (0.699, GRASP_Z):
            xyz, yaw, _ = b.sensors()
            measured = np.mean(
                [self.eyes.refine(self.snap("palm"), xyz, yaw) for _ in range(3)], axis=0
            )
            if np.linalg.norm(measured - self.xy) > 0.016:
                raise ValueError("inconsistent palm reading")
            self.xy = measured
            self.move("align", np.r_[self.xy, h], 0.0, 10)
            self.move("settle", np.r_[self.xy, h], 0.0, 4)
        self.row["refined_mm"] = self.distance(self.xy)
        self.read()
        # Split long travel into independent grasps. Only new visual readings
        # determine the residual and whether another grasp is needed.
        for _ in range(4):
            remaining = self.goal - self.estimate
            if abs(remaining) < math.radians(3.6):
                break
            chunks = math.ceil(abs(remaining) / math.radians(86))
            self.local = self.estimate + remaining / chunks
            self.cycle += 1
            if not self.turn():
                break
        clear = b.sensors()[2] > 0.028
        self.row["released"] = bool(b.contacts() == 0 and clear)
        if clear:
            self.move("withdraw", np.r_[self.xy, 0.735], self.yaw, 17)
        self.row["complete"] = True

    def turn(self):
        b = self.b
        # Choose a neutral hand posture with room on both sides of the joint limits.
        origin = float(np.clip((self.estimate - self.local) * 0.55, -0.84, 0.84))
        self.move("orient", self.xyz, origin, max(5, math.ceil(abs(origin - self.yaw) / 0.057)))
        self.move("settle", self.xyz, origin, 6)
        self.row["approach_mm"] = self.distance(b.sensors()[0][:2])
        return self.rotate(origin, b.sensors()[1])

    def drive_hand(self, drive):
        self.motor.step(self.xyz, self.yaw, drive)

    def rotate(self, origin, last):
        b = self.b
        self.stage = "turn"
        self.eyes.policy.reset()
        previous = drive = OPEN
        fine = abs(self.local - self.estimate) < math.radians(20)
        for t in range(66):
            # After the nominal horizon keep sampling until the fingers clear
            # the widest supported knob. Never open the grip on a timer.
            if t >= 42 and b.sensors()[2] > 0.029 and drive > 0.029:
                break
            yaw, gap = self.read()
            delta = wrap(yaw - last) * 30
            last = yaw
            ref, inward, _ = self.eyes.policy.command(
                self.estimate, self.local, yaw - origin, delta, gap
            )
            opening = OPEN - inward * 1.16
            demand = opening + (opening - previous) + np.sign(opening - previous) * 0.0012
            previous = opening
            target = float(np.clip(origin + ref, -1.95, 1.95))
            if fine:
                # For small corrections the learned release can outrun the
                # loaded pads. Limit wrist motion and outward jaw speed only.
                target = self.yaw + np.clip(target - self.yaw, -0.045, 0.045)
                demand = min(demand, drive + 0.0015)
            self.yaw = target
            drive = float(np.clip(demand, -0.004, OPEN))
            if self.kick and self.cycle == 1 and t == 22:
                # A test disturbance, never an actuator command.
                b.d.joint("dial").qvel[0] += 7.5 if self.row["start"] > self.row["goal"] else -7.5
            self.drive_hand(drive)
            self.log()
        self.stage = "hold"
        for _ in range(6):
            self.drive_hand(drive)
            self.log()
        self.read()
        return b.sensors()[2] > 0.028

    def distance(self, xy):
        return round(float(np.linalg.norm(self.b.d.body("dial").xpos[:2] - xy) * 1000), 3)

    def run(self):
        try:
            self.act()
        except ValueError as exc:
            self.row.update(failure=str(exc), stage=self.stage)
        shaft = self.b.d.joint("dial")
        err = abs(math.degrees(shaft.qpos[0] - self.goal))
        self.row.update(
            cycles=self.cycle,
            final=round(math.degrees(shaft.qpos[0]), 3),
            error=round(err, 3),
            bilateral_ms=self.bilateral,
            grasp_deg=round(math.degrees(self.travel), 2),
            speed=round(float(shaft.qvel[0]), 4),
            obstructions=self.unsafe,
            compression_mm=round(self.peak * 1000, 3),
            read_mae=round(math.degrees(np.mean(self.err)), 3) if self.err else None,
            steps=self.motor.t,
        )
        self.row["grasped"] = bool(self.bilateral >= 40 and abs(self.travel) > 0.055)
        self.row["passed"] = bool(
            self.row.get("complete")
            and self.row.get("released")
            and (self.row["grasped"] or abs(self.row["start"] - self.row["goal"]) <= 5)
            and self.unsafe == 0
            and err <= 5
            and abs(shaft.qvel[0]) < 0.1
        )
        return self.row
