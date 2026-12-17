"""Physical seven-joint Taku workcell and two calibrated RGB cameras."""

import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .arm_kinematics import VerticalArm
from .rotary_scene import DESIGNS as TRAIN
from .rotary_scene import fixture
from .scene import FINGERS, TABLE, camera, compile_scene, vec

CENTER = np.array([0.265, -0.20])
GRASP_Z = TABLE + 0.025
FACE_Z = TABLE + 0.060
SURVEY = np.array([1.52, -0.20, 1.91])
DEPTH = np.linalg.norm(SURVEY - [*CENTER, FACE_Z])
FORWARD = (np.array([*CENTER, FACE_Z]) - SURVEY) / DEPTH
RIGHT = np.array([-FORWARD[2], 0.0, FORWARD[0]])
WIDTH = 0.422
WIDE = 192
EYE = 96
CAM_Z = 0.066
TAN = 1.19
OPEN = 0.034
DESIGNS = {**TRAIN, "nickel": (0.0205, 0.84, ".135 .135 .135", ".66 .66 .66")}


def build(design, *, pedestal=False):
    r, mu, *_ = DESIGNS[design]
    template = fixture(design, DESIGNS)

    def customize(world, asset):
        for g in list(world.findall("geom")):
            if g.get("name", "").startswith(("left", "right")):
                world.remove(g)
        for name in ("red", "green", "blue"):
            world.remove(world.find(f"body[@name='{name}']"))
        world.find("geom[@name='worktop']").set("rgba", ".19 .24 .255 1")
        for mat in template.find("asset").findall("material"):
            asset.append(mat)
        panel = ET.SubElement(world, "body", name="panel", pos=vec([*CENTER, TABLE]))
        if pedestal:
            ET.SubElement(
                world,
                "geom",
                name="stand",
                type="box",
                size=".058 .055 .02",
                pos=vec([*CENTER, TABLE + 0.02]),
                material="graphite",
            )
            camera(world, "side", (0.48, -0.95, 1.94), (*CENTER, 0.74), 20, (0, 1, 0))
        base = template.find("worldbody")
        for i, g in enumerate(base.findall("geom")):
            if i == 0:
                g.set("size", ".070 .067 .006")
                g.set("name", "mount")
            else:
                g.set("contype", "0")
                g.set("conaffinity", "0")
            panel.append(g)
        cap = base.find("body[@name='dial']")
        panel.append(cap)
        cap.remove(cap.find("geom[@type='sphere']"))
        for g in cap.findall("geom"):
            g.set("contype", "0")
            g.set("conaffinity", "0")
            if g.get("pos") == "0 0 -0.018":
                g.set("size", vec([r - 0.006, 0.003]))
        if design == "nickel":
            paddle = cap.findall("geom")[-1]
            cap.remove(paddle)
            for i in range(9):
                ET.SubElement(
                    cap,
                    "geom",
                    type="box",
                    size=vec([r * 0.053, r * (0.23 - 0.012 * i), 0.0023]),
                    pos=vec([r * (i + 0.5) / 10, 0, 0.0186]),
                    material="handle",
                    contype="0",
                    conaffinity="0",
                )
            ET.SubElement(
                cap,
                "geom",
                type="cylinder",
                pos="0 0 .0205",
                size=".003 .0005",
                material="alloy",
                contype="0",
                conaffinity="0",
            )
        # A raised cylindrical drum and a narrower collar below the finger pads.
        for name, radius, z, h in (("drum", r, 0, 0.015), ("collar", r - 0.006, -0.018, 0.003)):
            ET.SubElement(
                cap,
                "geom",
                type="cylinder",
                name=name,
                rgba="0 0 0 0",
                size=vec([radius, h]),
                pos=vec([0, 0, z]),
                friction=vec([mu, 0.005, 0.0001]),
                priority="2",
                solref=".004 1",
                solimp=".97 .999 .001",
            )
        ET.SubElement(
            cap,
            "geom",
            type="box",
            name="lever",
            rgba="0 0 0 0",
            size=vec([r * 0.63, r * 0.166, 0.0023]),
            pos=vec([r * 0.36, 0, 0.0186]),
        )
        camera(
            world,
            "survey",
            SURVEY,
            (*CENTER, FACE_Z),
            math.degrees(2 * math.atan(WIDTH / 2 / DEPTH)),
            (0, 1, 0),
        )
        wrist = world.find(".//body[@name='right_wrist_roll_link']")
        ET.SubElement(
            wrist,
            "camera",
            name="palm",
            pos=vec([-0.02852, 0, -0.247527 + CAM_Z]),
            fovy=str(math.degrees(2 * math.atan(TAN))),
        )
        camera(world, "cell", (1.23, -1.07, 1.40), (0.10, -0.10, 0.975), 45)
        camera(world, "detail", (0.57, -0.55, 0.98), (*CENTER, 0.73), 38)

    return compile_scene(customize=customize)


class Bench:
    def __init__(self, design="graphite", *, pedestal=False):
        self.design = design
        self.m = build(design, pedestal=pedestal)
        self.d = mj.MjData(self.m)
        self.arm = VerticalArm(self.m)
        self.pads = {self.m.body(name.replace("_joint", "_link")).id for name in FINGERS}
        self.dial = self.m.body("dial").id
        self.rgb = mj.Renderer(self.m, WIDE, WIDE)
        self.hand = mj.Renderer(self.m, EYE, EYE)

    def close(self):
        self.hand.close()
        self.rgb.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def set_pose(self, xyz, yaw=0.0, gap=OPEN, q=None):
        d, a = self.d, self.arm
        q = a.solve(np.array(xyz), q, yaw)
        d.qpos[a.q] = q
        d.joint(FINGERS[0]).qpos[0] = -gap
        d.joint(FINGERS[1]).qpos[0] = gap
        d.ctrl[a.a] = np.r_[q, gap]
        mj.mj_forward(self.m, d)
        return q

    def initialize(self, xy, angle, xyz, yaw=0):
        mj.mj_resetData(self.m, self.d)
        self.m.body("panel").pos[:2] = xy
        self.d.joint("dial").qpos[0] = angle
        self.set_pose(xyz, yaw)

    def image(self, cam):
        r = self.hand if cam == "palm" else self.rgb
        r.update_scene(self.d, camera=cam)
        return r.render()

    def contacts(self):
        pair = set()
        for c in self.d.contact:
            ids = set(self.m.geom_bodyid[c.geom])
            if self.dial in ids:
                pair.update(ids.intersection(self.pads))
        return len(pair)

    def sensors(self):
        d = self.d
        q = d.qpos[self.arm.q].copy()
        xyz, rot = self.arm.pose(q)
        gap = (d.joint(FINGERS[1]).qpos[0] - d.joint(FINGERS[0]).qpos[0]) * 0.5
        return xyz, np.arctan2(rot[1, 0], rot[0, 0]), gap


def survey_xy(delta):
    """Intersect the calibrated camera ray with the top of the selector."""
    ray = FORWARD + (delta[0] * RIGHT - np.array([0.0, delta[1], 0.0])) * WIDTH / DEPTH
    return SURVEY[:2] + ray[:2] * (FACE_Z - SURVEY[2]) / ray[2]


def sample(seed):
    rng = np.random.default_rng(seed)
    xy = rng.uniform([0.187, -0.317], [0.34, -0.082])
    while True:
        p = rng.uniform([0.16, -0.326, 0.754], [0.313, -0.078, 0.808])
        if np.linalg.norm(p[:2] - xy) > 0.107:
            break
    yaw = rng.uniform(-0.46, 0.42)
    start = rng.uniform(-73, 73)
    delta = rng.uniform(22, 85)
    direction = rng.choice([-1, 1])
    if abs(start + direction * delta) > 88:
        direction = -direction
    return xy, p, yaw, start, start + direction * delta


def finish(m, seed):
    rng = np.random.default_rng(seed + 123451)
    m.geom("worktop").rgba[:3] = rng.uniform(0.10, 0.44) * rng.uniform(0.78, 1.16, size=3)
    m.mat("case").rgba[:3] = rng.uniform(0.10, 0.47) * rng.uniform(0.80, 1.18, size=3)
    m.light_diffuse[-1] = rng.uniform(0.47, 0.84) * rng.uniform(0.83, 1.13, size=3)
    m.light_dir[-1] = [*rng.uniform(-0.5, 0.5, 2), -1.0]
    m.geom("drum").friction[0] = rng.uniform(0.65, 1.3)
    m.dof_damping[m.joint("dial").dofadr[0]] = rng.uniform(0.001, 0.0023)


class Motor:
    """Interpolate joint targets between visual ticks, keeping MuJoCo in the loop."""

    def __init__(self, b, observe=None):
        self.b = b
        self.observe = observe
        self.q = b.d.qpos[b.arm.q].copy()
        actuators = b.arm.a[:7]
        self.feed = -b.m.actuator_biasprm[actuators, 2] / b.m.actuator_gainprm[actuators, 0]
        self.t = 0

    def step(self, xyz, yaw, gap):
        goal = self.b.arm.solve(xyz, self.q, yaw)
        self.apply(goal, gap)

    def apply(self, goal, gap):
        n = (33, 34, 33)[self.t % 3]
        self.t += 1
        b = self.b
        m, d, a = b.m, b.d, b.arm
        diff = goal - self.q
        lead = self.feed * diff / (n * 0.001)
        opening = d.ctrl[a.a[-1]]
        for j in range(1, n + 1):
            pos = self.q + diff * j / n + lead
            d.ctrl[a.a[:7]] = np.clip(pos, *a.limits[:7].T)
            d.ctrl[a.a[-1]] = opening + (gap - opening) * j / n
            mj.mj_step(m, d)
            if self.observe and d.ncon:
                self.observe()
        self.q = goal
        mj.mj_forward(m, d)
