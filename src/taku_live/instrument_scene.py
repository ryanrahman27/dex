"""Contact bench. Only the Taku arm and fingers have actuators."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .scene import FINGERS, TABLE, camera, compile_scene, vec
from .sim import World
from .workshop_scene import DARK, INK, METAL, PAPER, bolt, geom, props

SIZE = 256
PARK = np.array([0.132, -0.245, 0.778])
SPAN = np.deg2rad(220)
STROKE = 0.104
CHANNELS = (
    "hub",
    "dial_cap",
    "origin",
    "linear_cap",
    "plug_cap",
    "socket_cap",
    "left_mark",
    "right_mark",
)
COLORS = (
    ".94 .05 .68",
    "1 .70 .015",
    ".51 .10 .98",
    ".045 .87 .27",
    ".99 .07 .025",
    ".035 .29 .97",
    ".035 .89 .94",
    ".035 .89 .94",
)
# crank radius, grip radius, barrel half-width, radial socket clearance
PROFILES = {
    "graphite": (0.042, 0.012, 0.017, 0.004),
    "ivory": (0.039, 0.013, 0.019, 0.0035),
    "marine": (0.045, 0.011, 0.016, 0.003),
    "oxide": (0.046, 0.0115, 0.018, 0.0025),
    "carbon": (0.038, 0.0125, 0.015, 0.002),
}
TRAIN = ("graphite", "ivory", "marine")
TEST = ("oxide", "carbon")
FLOOR = TABLE + 0.008
BRASS = ".77 .46 .20"


def tag(b, i, xyz, r):
    geom(b, CHANNELS[i], xyz, (r, 0.00045), COLORS[i], "cylinder")


def grip(b, name, x, r, i):
    geom(
        b,
        name,
        (x, 0, 0.041),
        (r, 0.016),
        DARK,
        "cylinder",
        physical=True,
        mass=".027",
        condim="4",
        friction="1.7 .002 .0001",
        solref=".004 1",
    )
    for z in (0.028, 0.054):
        geom(b, None, (x, 0, z), (r + 0.00015, 0.0008), METAL, "cylinder")
    tag(b, i, (x, 0, 0.0573), r * 0.91)


def panel(world, name, w, h):
    plate = ET.SubElement(world, "body", name=name, mocap="true")
    geom(plate, name + "_face", (0, 0, 0.006), (w, h, 0.006), ".175 .204 .23", physical=True)
    for x in (-w + 0.006, w - 0.006):
        for y in (-h + 0.006, h - 0.006):
            bolt(plate, x, y, 0.0123)
    return plate


def rotary(world, radius, r):
    plate = panel(world, "dial_plate", 0.079, 0.069)
    for rad, z, h, col in [
        (0.064, 0.013, 0.001, INK),
        (0.061, 0.014, 0.001, METAL),
        (0.060, 0.015, 0.001, DARK),
    ]:
        geom(plate, None, (0, 0, z), (rad, h), col, "cylinder")
    for i, a in enumerate(np.linspace(-SPAN / 2, SPAN / 2, 51)):
        long = i % 5 == 0
        u = 0.056 if long else 0.058
        geom(
            plate,
            None,
            (u * np.cos(a), u * np.sin(a), 0.01615),
            (0.0036 if long else 0.00135, 0.00055, 0.00015),
            BRASS if i > 39 else PAPER,
            euler=f"0 0 {a}",
        )
    rotor = ET.SubElement(world, "body", name="rotor")
    ET.SubElement(
        rotor,
        "joint",
        name="tune",
        type="hinge",
        axis="0 0 1",
        range="-2.01 2.01",
        damping=".002",
        frictionloss=".005",
        armature=".00008",
    )
    geom(
        rotor,
        "wheel",
        (0, 0, 0.020),
        (0.051, 0.004),
        ".34 .39 .44",
        "cylinder",
        physical=True,
        mass=".066",
    )
    geom(rotor, None, (0, 0, 0.0241), (0.049, 0.0002), ".096 .11 .127", "cylinder")
    geom(rotor, None, (0.031, 0, 0.02455), (0.020, 0.0018, 0.00018), PAPER)
    geom(rotor, None, (0, 0, 0.025), (0.018, 0.001), BRASS, "cylinder")
    tag(rotor, 0, (0, 0, 0.0262), 0.014)
    spinner = ET.SubElement(rotor, "body", name="spinner", pos=vec((radius, 0, 0)))
    ET.SubElement(
        spinner,
        "joint",
        name="bearing",
        type="hinge",
        axis="0 0 1",
        damping=".00004",
        armature=".000003",
    )
    grip(spinner, "crank", 0, r, 1)


def linear(world, r):
    p = panel(world, "track", 0.091, 0.031)
    geom(p, None, (0, 0, 0.0124), (0.068, 0.007, 0.00035), INK)
    for j in (-1, 1):
        geom(p, None, (0, 0.008 * j, 0.013), (0.068, 0.00055, 0.0005), METAL)
        for i, x in enumerate(np.linspace(-STROKE / 2, STROKE / 2, 21)):
            geom(
                p,
                None,
                (x, 0.017 * j, 0.01225),
                (0.00054, 0.0038 if i % 5 == 0 else 0.00165, 0.0002),
                PAPER,
            )
    tag(p, 2, (0.076, 0, 0.013), 0.010)
    b = ET.SubElement(world, "body", name="carriage")
    ET.SubElement(
        b,
        "joint",
        name="trim",
        type="slide",
        axis="1 0 0",
        range="-.055 .055",
        damping=".72",
        frictionloss=".14",
        armature=".015",
    )
    geom(b, None, (0, 0, 0.02), (0.014, 0.018, 0.005), BRASS, physical=True, mass=".027")
    grip(b, "thumb", 0, r, 3)


def patch(world, width, clearance):
    geom(
        world,
        "deck",
        (0.237, -0.19, TABLE + 0.004),
        (0.152, 0.211, 0.004),
        ".11 .135 .158",
        physical=True,
        friction=".34 .003 .0001",
    )
    for i, y in enumerate((-0.376, -0.004)):
        tag(world, 6 + i, (0.372, y, FLOOR + 0.0006), 0.011)
    p = ET.SubElement(world, "body", name="port", mocap="true")
    # A roof, sill, two guide cheeks, two lead-ins, and a blind back stop.
    for z in (0.002, 0.030):
        geom(p, None, (0.026, 0, z), (0.026, 0.037, 0.002), METAL, physical=True)
    for sign in (-1, 1):
        gap = 0.010 + clearance
        geom(
            p,
            None,
            (0.032, 0.012 * sign + sign * gap, 0.016),
            (0.020, 0.012, 0.012),
            DARK,
            physical=True,
        )
        geom(
            p,
            None,
            (0.0099, (gap + 0.009) * sign, 0.016),
            (0.008, 0.006, 0.011),
            BRASS,
            physical=True,
            euler=f"0 0 {-sign * 0.42}",
            friction=".32 .005 .0001",
        )
        for x in (0.006, 0.045):
            bolt(p, x, 0.030 * sign, 0.032)
    geom(p, None, (0.041, 0, 0.016), (0.011, 0.015, 0.012), INK, physical=True)
    geom(p, None, (0.026, 0, 0.033), (0.019, 0.023, 0.001), DARK)
    tag(p, 5, (0.026, 0, 0.0343), 0.013)
    b = ET.SubElement(world, "body", name="plug")
    ET.SubElement(b, "freejoint", name="lead")
    geom(
        b,
        "housing",
        (0, 0, 0),
        (0.020, width, 0.016),
        ".24 .25 .25",
        physical=True,
        mass=".033",
        condim="4",
        friction="1.35 .003 .0001",
        solref=".004 1",
    )
    geom(
        b,
        "blade",
        (0.034, 0, 0),
        (0.014, 0.010, 0.008),
        BRASS,
        physical=True,
        mass=".007",
        friction=".42 .003 .0001",
    )
    for y in np.linspace(-0.007, 0.007, 5):
        geom(b, None, (0.041, y, 0.0082), (0.005, 0.0007, 0.0002), PAPER)
    tag(b, 4, (0, 0, 0.01635), 0.013)
    for s in (-1, 1):
        geom(b, None, (s * 0.016, 0, 0), (0.001, width + 0.0003, 0.0163), METAL)
    # Flexible trailing cable, free distal end. No attachment to the robot.
    for i in range(6):
        b = ET.SubElement(b, "body", name=f"link_{i}", pos="-.020 0 0" if i == 0 else "-.014 0 0")
        ET.SubElement(
            b,
            "joint",
            name=f"bend_{i}",
            type="ball",
            stiffness=".002",
            damping=".00015",
            armature=".000001",
            range="0 .84",
        )
        geom(
            b,
            None,
            (-0.007, 0, 0),
            (0.004, 0.007),
            INK if i else BRASS,
            "capsule",
            euler="0 1.570796 0",
            physical=True,
            mass=".0017",
            friction=".55 .003 .0001",
        )


def build(profile):
    rad, r, width, gap = PROFILES[profile]

    def customize(world, asset):
        for g in list(world.findall("geom")):
            if g.get("name", "").startswith(("left", "right")):
                world.remove(g)
        for name in ("red", "green", "blue"):
            world.remove(world.find(f"body[@name='{name}']"))
        props(world, asset)
        patch(world, width, gap)
        rotary(world, rad, r)
        linear(world, r)
        camera(world, "scope", (1.74, -0.19, 3.42), (0.236, -0.19, 0.686), 8.6, (0, 1, 0))
        camera(world, "workshop", (0.756, -0.39, 1.388), (0.237, -0.19, 0.697), 27)

    return compile_scene(customize=customize)


class Arm(World):
    def reset(self, seed):
        self.d.qpos[self.c.q] = self.home
        self.d.ctrl[self.c.a[-1]] = 0.033
        self.hold()


class Instrument:
    def __init__(self, profile="graphite"):
        self.profile = profile
        self.w = Arm(model=build(profile))
        self.m, self.d = self.w.m, self.w.d
        self.q = self.w.c.solve(PARK, self.w.home)
        self.original = {
            k: getattr(self.m, k).copy()
            for k in (
                "body_mass",
                "body_inertia",
                "geom_friction",
                "geom_rgba",
                "cam_pos",
                "cam_fovy",
            )
        }
        self.ids = np.zeros(self.m.ngeom + 1, dtype=np.uint8)
        for i, name in enumerate(CHANNELS):
            self.ids[self.m.geom(name).id] = min(i + 1, 7)

    def reset(self, seed, swap=None):
        w, m, d = self.w, self.m, self.d
        r = np.random.default_rng(seed)
        self.noise = np.random.default_rng(seed + 910003)
        mj.mj_resetData(m, d)
        for k, v in self.original.items():
            getattr(m, k)[:] = v
        if swap is None:
            swap = bool(r.integers(2))
        y1, y2 = (-0.070, -0.310) if not swap else (-0.310, -0.070)
        hub = np.r_[r.uniform(0.2, 0.245), y1 + r.uniform(-0.006, 0.006), FLOOR]
        track = np.r_[r.uniform(0.197, 0.237), -0.19 + r.uniform(-0.005, 0.005), FLOOR]
        jack = np.r_[r.uniform(0.274, 0.302), y2 + r.uniform(-0.011, 0.011), FLOOR]
        # Reserve both directions of oblique travel for transfer tests.
        angle = 0.0
        if self.profile in TEST:
            angle = r.uniform(0.18, 0.30) * r.choice([-1, 1])
        m.jnt_axis[m.joint("trim").id] = [np.cos(angle), np.sin(angle), 0]
        m.body("rotor").pos[:] = hub
        m.body("carriage").pos[:] = track
        for joint, friction, damping in (("tune", 0.005, 0.002), ("trim", 0.14, 0.72)):
            k = m.joint(joint).dofadr[0]
            m.dof_frictionloss[k] = r.uniform(0.5, 1.7) * friction
            m.dof_damping[k] = r.uniform(0.6, 1.6) * damping
        for name in ("plug", "rotor", "carriage"):
            scale = r.uniform(0.6, 1.6)
            m.body(name).mass[:] *= scale
            m.body(name).inertia[:] *= scale
        for name in ("crank", "thumb", "housing"):
            m.geom(name).friction[0] = r.uniform(1.18, 1.92)
        m.light_diffuse[:] = r.uniform(0.38, 0.78)
        for name in ("deck", "dial_plate_face", "track_face", "desk_pad"):
            m.geom(name).rgba[:3] *= r.uniform(0.62, 1.84, 3)
        for name in CHANNELS:
            m.geom(name).rgba[:3] = np.clip(m.geom(name).rgba[:3] * r.uniform(0.80, 1.19, 3), 0, 1)
        m.camera("scope").pos[:] += r.uniform(-0.009, 0.009, 3)
        m.camera("scope").fovy[0] *= r.uniform(0.97, 1.03)
        mj.mj_setConst(m, w.c.fk)
        for name, xy in (("dial_plate", hub), ("track", track), ("port", jack)):
            d.mocap_pos[m.body(name).mocapid[0]] = xy
        d.mocap_quat[m.body("track").mocapid[0]] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
        a = r.uniform(-0.12, 0.12)
        d.joint("lead").qpos[:] = [
            r.uniform(0.161, 0.204),
            jack[1] + r.uniform(-0.026, 0.026),
            FLOOR + 0.0161,
            np.cos(a / 2),
            0,
            0,
            np.sin(a / 2),
        ]
        d.joint("tune").qpos[0] = r.uniform(-SPAN / 2, SPAN / 2)
        d.joint("trim").qpos[0] = r.uniform(-STROKE / 2, STROKE / 2)
        d.qpos[w.c.q] = w.c.solve(PARK + r.uniform(-0.003, 0.003, 3), self.q)
        for n, sign in zip(FINGERS, (-1, 1)):
            d.joint(n).qpos[0] = sign * 0.033
        d.ctrl[w.c.a] = np.r_[d.qpos[w.c.q], 0.033]
        w.hold()
        mj.mj_step(m, d, nstep=160)
        mj.mj_forward(m, d)

    def image(self, renderer, labels=False, noise=3):
        opt = mj.MjvOption()
        opt.geomgroup[2] = 0
        opt.geomgroup[3] = 1
        renderer.update_scene(self.d, camera="scope", scene_option=opt)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        rgb = renderer.render()
        if noise:
            rgb = np.clip(
                rgb * self.noise.uniform(0.94, 1.06, 3) + self.noise.normal(0, noise, rgb.shape),
                0,
                255,
            ).astype(np.uint8)
        if not labels:
            return rgb
        renderer.enable_segmentation_rendering()
        seg = renderer.render()[:, :, 0]
        renderer.disable_segmentation_rendering()
        return rgb, self.ids[seg], np.stack([self.d.geom(k).xpos[:2] for k in CHANNELS])
