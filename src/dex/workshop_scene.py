"""A physical switch assembly bench. SI units, positive slide displacement opens the drawer."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .scene import FINGERS, TABLE, camera, compile_scene, vec
from .sim import World

PARTS = ("red", "gold", "blue")
BODY = ("red", "green", "blue")  # Keep the robot world's free-joint identifiers.
SLOTS = ("one", "two", "three")
COLOR = (".90 .10 .045", ".98 .67 .035", ".035 .30 .94")
STUDIO = Path(__file__).with_name("studio")
REST = np.array([0.133, -0.232, 0.778])
DRAWER = np.array([0.315, -0.107, TABLE])
PANEL = np.array([0.222, -0.292, TABLE])
TRAVEL = 0.102
PITCH = 0.066
ROW = 0.075
SIZE = 192
DARK = ".078 .10 .132"
INK = ".035 .045 .055"
METAL = ".49 .54 .56"
PAPER = ".84 .83 .74"
LIGHT = ".94 .96 .94"
MINT = ".036 .84 .38"
VIOLET = ".76 .14 .96"
TURQ = ".015 .86 .92"
PROFILES = {
    "studio": (0.021, 0.018, 0.011, 0.015),
    "wide": (0.023, 0.019, 0.0115, 0.016),
    "slim": (0.020, 0.016, 0.010, 0.014),
    "alloy": (0.022, 0.017, 0.0118, 0.016),
    "compact": (0.0205, 0.0185, 0.0108, 0.0145),
}
TRAIN = ("studio", "wide", "slim")
HELD_OUT = ("alloy", "compact")
TOP = 0.674
KNOB = 0.681
BUTTON = 0.691


def geom(parent, name, pos, size, color, kind="box", physical=False, **attrs):
    if name:
        attrs["name"] = name
    if not physical:
        attrs.update(contype="0", conaffinity="0", mass="0")
    if color:
        attrs["rgba"] = color + " 1"
    if size:
        attrs["size"] = vec(size)
    return ET.SubElement(parent, "geom", type=kind, pos=vec(pos), **attrs)


def bolt(parent, x, y, z, r=0.002):
    geom(parent, None, (x, y, z), (r, 0.00045), METAL, "cylinder")
    geom(parent, None, (x, y, z + 0.0005), (r * 0.72, r * 0.12, 0.00012), INK, euler="0 0 .45")


def props(world, asset):
    for name in ("wood", "pliers", "combination_wrench", "screwdriver", "metal_tool_chest"):
        ET.SubElement(asset, "texture", type="2d", name=name, file=str(STUDIO / (name + ".png")))
        ET.SubElement(asset, "material", name=name, texture=name, specular=".18", shininess=".32")
    top = world.find("geom[@name='worktop']")
    top.set("size", ".32 .42 .022")
    top.set("pos", ".31 -.19 .628")
    top.set("material", "wood")
    top.attrib.pop("rgba")
    geom(world, "desk_pad", (0.269, -0.193, 0.6507), (0.187, 0.226, 0.0007), DARK)
    for name, pos, angle, scale in [
        ("pliers", (0.266, 0.093, TABLE + 0.001), 0.24, 0.86),
        ("screwdriver", (0.294, -0.493, TABLE + 0.001), -0.17, 0.85),
        ("combination_wrench", (0.498, -0.270, TABLE + 0.001), 1.36, 0.65),
        ("metal_tool_chest", (0.51, 0.12, TABLE + 0.001), 1.57, 0.33),
    ]:
        ET.SubElement(
            asset, "mesh", name=name, file=str(STUDIO / (name + ".obj")), scale=vec([scale] * 3)
        )
        geom(
            world,
            "prop_" + name,
            pos,
            None,
            None,
            "mesh",
            mesh=name,
            material=name,
            euler=f"0 0 {angle}",
        )
    # Etched measuring scales and a graphite service mat.
    for k in range(49):
        geom(
            world,
            None,
            (0.094 + k * 0.0073, -0.413, 0.6515),
            (0.00032, 0.004 if k % 5 == 0 else 0.002, 0.0001),
            METAL,
        )
    for k in range(36):
        geom(
            world,
            None,
            (0.449, -0.39 + k * 0.0116, 0.6515),
            (0.003 if k % 5 == 0 else 0.0015, 0.00032, 0.0001),
            METAL,
        )
    for j in range(3):
        geom(
            world, None, (0.354 + j * 0.012, -0.395, 0.6516), (0.004, 0.004, 0.0002), ".76 .43 .19"
        )
    world.find("geom[@name='floor']").set("rgba", ".048 .058 .079 1")


def rack(world):
    frame = ET.SubElement(world, "body", name="cabinet", pos=vec(DRAWER), mocap="true")
    geom(frame, "cover", (0.065, 0, 0.066), (0.062, 0.131, 0.004), ".24 .30 .355", physical=True)
    geom(frame, None, (0.065, 0, 0.0703), (0.060, 0.126, 0.0003), ".13 .155 .195")
    for sign in (-1, 1):
        geom(frame, None, (0.065, sign * 0.128, 0.032), (0.063, 0.003, 0.032), METAL, physical=True)
        geom(frame, None, (0.067, sign * 0.117, 0.071), (0.049, 0.0007, 0.00035), METAL)
        for x in (0.011, 0.119):
            bolt(frame, x, sign * 0.118, 0.071)
    for k in range(12):
        geom(frame, None, (0.088, 0.019 + k * 0.006, 0.071), (0.020, 0.0015, 0.00045), INK)
    for k in range(3):
        geom(
            frame, None, (0.104, -0.103 + k * 0.012, 0.071), (0.010, 0.0035, 0.00045), ".85 .39 .12"
        )
    drawer = ET.SubElement(world, "body", name="drawer", pos=vec(DRAWER))
    ET.SubElement(
        drawer,
        "joint",
        name="rail",
        type="slide",
        axis="-1 0 0",
        range=f"0 {TRAVEL}",
        damping="2.0",
        frictionloss=".22",
        solreflimit=".005 1",
        armature=".025",
    )
    geom(
        drawer,
        "tray",
        (0.052, 0, 0.0104),
        (0.051, 0.109, 0.0034),
        ".21 .23 .245",
        physical=True,
        mass=".105",
    )
    geom(
        drawer,
        "apron",
        (0, 0, 0.032),
        (0.003, 0.109, 0.027),
        ".285 .34 .37",
        physical=True,
        mass=".033",
    )
    geom(drawer, None, (-0.014, 0, 0.033), (0.013, 0.010, 0.006), METAL)
    geom(
        drawer,
        "handle",
        (-0.029, 0, 0.048),
        (0.014, 0.018, 0.017),
        MINT,
        physical=True,
        friction="1.65 .006 .0002",
        mass=".026",
        condim="4",
        solref=".006 1",
    )
    for k in range(4):
        geom(drawer, None, (-0.038 + 0.006 * k, 0, 0.0652), (0.0007, 0.012, 0.0002), ".16 .47 .27")
    # Three recessed carriers. Their rims support the shoulders above each stem.
    for index in range(3):
        y = (index - 1) * ROW
        for sign in (-1, 1):
            geom(
                drawer,
                f"carrier{index}_{sign}",
                (0.050 + sign * 0.026, y, 0.0185),
                (0.010, 0.032, 0.0055),
                ".37 .415 .425",
                physical=True,
                mass=".004",
            )
            geom(
                drawer,
                None,
                (0.050, y + sign * 0.029, 0.0185),
                (0.016, 0.003, 0.0055),
                ".37 .415 .425",
                physical=True,
                mass=".003",
            )
            geom(drawer, None, (0.050 + sign * 0.032, y, 0.0244), (0.002, 0.020, 0.0004), VIOLET)
    return drawer


def console(world):
    p = ET.SubElement(world, "body", name="console", mocap="true", pos=vec(PANEL))
    geom(p, "case", (0, -0.024, 0.0055), (0.113, 0.073, 0.004), ".33 .345 .335", physical=True)
    for sign in (-1, 1):
        geom(
            p,
            None,
            (sign * 0.111, -0.024, 0.014),
            (0.004, 0.075, 0.012),
            None,
            material="wood",
            physical=True,
        )
        for y in (0.040, -0.086):
            bolt(p, sign * 0.099, y, 0.0245, 0.0024)
    # The deck is built around genuine open cavities. No collision plane spans them.
    for i, x in enumerate((-PITCH, 0, PITCH)):
        for sign in (-1, 1):
            geom(
                p,
                f"rim{i}_{sign}",
                (x + sign * 0.025, 0, 0.017),
                (0.008, 0.020, 0.007),
                PAPER,
                physical=True,
            )
            geom(
                p,
                f"seat{i}_{sign}",
                (x, sign * 0.030, 0.017),
                (0.033, 0.010, 0.007),
                PAPER,
                physical=True,
            )
            geom(p, None, (x + sign * 0.027, 0, 0.02435), (0.002, 0.0175, 0.00035), VIOLET)
            geom(p, None, (x, sign * 0.022, 0.02435), (0.029, 0.002, 0.00035), VIOLET)
        # Bottom the 10 mm stem against a depth stop before a shoulder can tip
        # into the opening. Keep 0.2 mm of clearance at nominal seating depth.
        geom(p, f"stop{i}", (x, 0, 0.01165), (0.0168, 0.0199, 0.00215), INK, physical=True)
        for j in range(i + 1):
            geom(p, None, (x + 0.005 * (j - i / 2), 0.032, 0.0244), (0.00138, 0.003, 0.0004), INK)
    for sign in (-1, 1):
        geom(p, None, (sign * 0.103, -0.024, 0.017), (0.004, 0.072, 0.007), PAPER, physical=True)
    geom(p, None, (0, 0.044, 0.017), (0.100, 0.004, 0.007), PAPER, physical=True)
    geom(p, None, (0, -0.068, 0.017), (0.10, 0.028, 0.007), PAPER)
    geom(p, None, (0, -0.068, 0.0243), (0.094, 0.023, 0.0003), INK)
    for j in range(12):
        geom(p, None, (-0.082 + 0.004 * j, -0.068, 0.0248), (0.001, 0.012, 0.00025), ".30 .34 .345")
    for k in range(3):
        geom(
            p,
            f"lamp_{k}",
            (0.046 + k * 0.013, -0.068, 0.025),
            (0.0034, 0.00065),
            ".21 .26 .24",
            "cylinder",
        )
    geom(p, None, (0, -0.068, 0.025), (0.024, 0.0015), METAL, "cylinder")
    switch = ET.SubElement(world, "body", name="test_switch", pos=vec(PANEL))
    ET.SubElement(
        switch,
        "joint",
        name="push",
        type="slide",
        axis="0 0 -1",
        range="0 .009",
        stiffness="185",
        damping="2.3",
    )
    geom(
        switch,
        "button",
        (0, -0.068, 0.034),
        (0.019, 0.007),
        TURQ,
        "cylinder",
        physical=True,
        mass=".009",
    )
    geom(switch, None, (0, -0.068, 0.0412), (0.009, 0.0002), INK, "cylinder")
    geom(switch, None, (0, -0.068, 0.0415), (0.0068, 0.0002), TURQ, "cylinder")
    geom(switch, None, (0, -0.061, 0.0418), (0.0013, 0.005, 0.0002), INK)


def build(profile):
    x, y, stem, h = PROFILES[profile]

    def customize(world, asset):
        for g in list(world.findall("geom")):
            if g.get("name", "").startswith(("left", "right")):
                world.remove(g)
        props(world, asset)
        rack(world)
        console(world)
        for i, name in enumerate(BODY):
            b = world.find(f"body[@name='{name}']")
            b.remove(b.find("geom"))
            geom(
                b,
                name,
                (0, 0, 0),
                (x, y, h),
                COLOR[i],
                physical=True,
                friction="1.24 .006 .0002",
                mass=".030",
                solref=".005 1",
                condim="4",
            )
            geom(
                b,
                name + "_stem",
                (0, 0, -h - 0.005),
                (stem, stem, 0.005),
                INK,
                physical=True,
                mass=".005",
            )
            geom(b, None, (0, 0, h + 0.0006), (x - 0.0017, y - 0.0017, 0.0006), COLOR[i])
            geom(b, None, (0, 0, h + 0.00128), (0.010, 0.00012), INK, "cylinder")
            geom(b, None, (0, 0, h + 0.00145), (0.008, 0.0001), COLOR[i], "cylinder")
            for j in range(i + 1):
                geom(b, None, ((j - i / 2) * 0.004, 0, h + 0.00165), (0.001, 0.004, 0.0001), LIGHT)
            for sign in (-1, 1):
                geom(
                    b,
                    None,
                    (sign * (x + 0.00015), 0, -h + 0.003),
                    (0.00015, y - 0.001, 0.0015),
                    INK,
                )
        camera(world, "parts_eye", (1.34, -0.19, 2.75), (0.234, -0.19, 0.685), 11.7, (0, 1, 0))
        camera(world, "workshop", (0.69, -0.49, 1.36), (0.247, -0.19, 0.70), 27)
        camera(world, "portrait", (0.94, -0.77, 1.47), (0.145, -0.16, 0.846), 36)
        camera(world, "socket", (0.518, -0.546, 1.047), (0.224, -0.293, 0.698), 24)

    return compile_scene(customize=customize)


def observe(renderer, data, labels=False):
    opt = mj.MjvOption()
    opt.geomgroup[2] = 0
    opt.geomgroup[3] = 1
    renderer.update_scene(data, camera="parts_eye", scene_option=opt)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    rgb = renderer.render()
    if not labels:
        return rgb
    renderer.enable_segmentation_rendering()
    seg = renderer.render()[:, :, 0]
    renderer.disable_segmentation_rendering()
    return rgb, seg


class Workshop:
    def __init__(self, profile="studio"):
        self.profile = profile
        self.w = World(model=build(profile))
        self.m, self.d = self.w.m, self.w.d
        m = self.m
        self.q = self.w.c.solve(REST, self.w.home)
        self.cam = m.camera("parts_eye").pos.copy()
        self.original = {
            k: getattr(m, k).copy()
            for k in ("body_pos", "body_mass", "body_inertia", "geom_rgba", "geom_friction")
        }
        self.groups = np.zeros(m.ngeom + 1, dtype=np.uint8)
        for i in range(m.ngeom):
            name = m.body(m.geom_bodyid[i]).name
            label = 0
            if name in BODY and np.max(m.geom_rgba[i, :3]) - np.min(m.geom_rgba[i, :3]) > 0.3:
                label = 1 + BODY.index(name)
            if m.geom(i).name == "handle":
                label = 4
            if name == "console" and m.geom_rgba[i, 2] > 0.90 and m.geom_rgba[i, 1] < 0.2:
                label = 5
            if name == "drawer" and m.geom_rgba[i, 2] > 0.90 and m.geom_rgba[i, 1] < 0.2:
                label = 6
            if name == "test_switch" and m.geom_rgba[i, 1] > 0.65:
                label = 7
            self.groups[i] = label
        self.rail = m.joint("rail").dofadr[0]

    def reset(self, seed, opened=0.0, installed=None):
        """Randomize once. Keys are named by color and their carrier order is shuffled."""
        w, m, d = self.w, self.m, self.d
        r = np.random.default_rng(seed)
        mj.mj_resetData(m, d)
        for k, v in self.original.items():
            getattr(m, k)[:] = v
        self.origin = DRAWER + np.r_[r.uniform(-0.004, 0.004), r.uniform(-0.006, 0.006), 0]
        self.panel = PANEL + np.r_[r.uniform(-0.009, 0.009), r.uniform(-0.008, 0.008), 0]
        m.body("drawer").pos[:] = self.origin
        m.body("test_switch").pos[:] = self.panel
        m.dof_damping[self.rail] = r.uniform(1.4, 2.8)
        m.dof_frictionloss[self.rail] = r.uniform(0.14, 0.33)
        m.geom("handle").friction[0] = r.uniform(1.3, 1.85)
        m.light_diffuse[:] = r.uniform(0.42, 0.76)
        m.camera("parts_eye").pos[:] = self.cam + r.uniform(-0.0015, 0.0015, 3)
        m.geom("desk_pad").rgba[:3] *= r.uniform(0.72, 1.75)
        for k in range(1, 8):
            idx = np.flatnonzero(self.groups == k)
            m.geom_rgba[idx, :3] = np.clip(m.geom_rgba[idx, :3] * r.uniform(0.79, 1.12, 3), 0, 1)
        for name in (*BODY, "drawer"):
            scale = r.uniform(0.77, 1.25) * (1.17 if self.profile == "alloy" else 1.0)
            m.body(name).mass[:] *= scale
            m.body(name).inertia[:] *= scale
            if name in BODY:
                m.geom(name).friction[0] = r.uniform(0.82, 1.55)
        mj.mj_setConst(m, w.c.fk)
        d.mocap_pos[m.body("cabinet").mocapid[0]] = self.origin
        d.mocap_pos[m.body("console").mocapid[0]] = self.panel
        self.carriers = r.permutation(3)
        if installed is None:
            installed = {}
        d.joint("rail").qpos[0] = opened * TRAVEL
        for i, name in enumerate(BODY):
            x, y = self.socket(installed[i]) if i in installed else self.carrier(self.carriers[i])
            angle = r.uniform(-0.047, 0.047)
            x, y = np.array([x, y]) + r.uniform(-0.0016, 0.0016, 2)
            d.joint(name).qpos[:] = [
                x,
                y,
                TOP + PROFILES[self.profile][3] + 0.0001,
                np.cos(angle / 2),
                0,
                0,
                np.sin(angle / 2),
            ]
        d.qpos[w.c.q] = w.c.solve(REST + r.uniform(-0.003, 0.003, 3), self.q)
        for n, sign in zip(FINGERS, (-1, 1)):
            d.joint(n).qpos[0] = sign * 0.033
        d.ctrl[w.c.a] = np.r_[d.qpos[w.c.q], 0.033]
        w.hold()
        mj.mj_step(m, d, nstep=180)
        mj.mj_forward(m, d)
        self.verified = False

    @property
    def slide(self):
        return float(self.d.joint("rail").qpos[0])

    def socket(self, i):
        return self.panel[:2] + [(i - 1) * PITCH, 0]

    def carrier(self, i):
        return self.origin[:2] + [0.05 - self.slide, (i - 1) * ROW]

    def targets(self):
        return np.stack(
            [
                *(self.w.pos(k)[:2] for k in BODY),
                self.d.geom("handle").xpos[:2],
                *(self.socket(j) for j in range(3)),
                *(self.carrier(j) for j in range(3)),
                self.d.geom("button").xpos[:2],
            ]
        )
