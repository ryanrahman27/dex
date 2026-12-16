"""Compose a fixed-base Taku workcell from the pinned upstream MJCF."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

TABLE = 0.65
HALF = 0.021
COLORS = {"blue": ".04 .33 .94", "green": ".03 .74 .43", "red": ".97 .13 .07"}
BINS = {"left": (0.301, -0.098), "right": (0.301, -0.282)}
ARM = tuple(
    "right_" + name + "_joint"
    for name in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_yaw",
        "wrist_pitch",
        "wrist_roll",
    )
)
FINGERS = ("right_gripper_front_joint", "right_gripper_rear_joint")
GRIP = "right_gripper_joint"
CAMERAS = ("overview", "table", "wrist", "overhead", "servo")
EYE = (0.25, -0.19, 2.65)
FOV = 13.0


def vec(x):
    return " ".join(map(str, x))


def camera(parent, name, eye, focus, fovy, up=(0, 0, 1)):
    z = np.subtract(eye, focus)
    right = np.cross(up, z)
    ET.SubElement(
        parent,
        "camera",
        name=name,
        pos=vec(eye),
        fovy=str(fovy),
        xyaxes=vec([*right, *np.cross(z, right)]),
    )


def box(parent, name, pos, size, color, **kwargs):
    ET.SubElement(
        parent,
        "geom",
        name=name,
        type="box",
        pos=vec(pos),
        size=vec(size),
        rgba=color + " 1",
        **kwargs,
    )


def compile_scene(folder=Path("assets/dyna_taku"), *, customize=None, movable=False):
    """Keep all right-arm joints dynamic. Bake the other joints at a fixed posture."""
    folder = Path(folder).resolve()
    if not (folder / "taku.xml").exists():
        raise FileNotFoundError(
            "Missing Taku assets. Run uv run python scripts/fetch_assets.py first."
        )
    root = ET.parse(folder / "taku.xml").getroot()
    root.find("compiler").set("meshdir", (folder / "assets").as_posix())
    root.find("compiler").set("texturedir", folder.as_posix())
    root.remove(root.find("keyframe"))
    world = root.find("worldbody")
    fixed = {
        "folding_low_joint": -0.15,
        "folding_high_joint": 0.6,
        "waist_pitch_joint": -0.1,
        "head_pitch_joint": 0.24,
        "left_shoulder_roll_joint": 0.22,
    }
    for body in world.iter("body"):
        for j in body.findall("freejoint") + body.findall("joint"):
            name = j.get("name")
            if name in (*ARM, *FINGERS):
                body.set("gravcomp", "1")
                continue
            if name in fixed:
                body.set("axisangle", j.get("axis") + " " + str(fixed[name]))
            body.remove(j)
    actuators = root.find("actuator")
    for a in list(actuators):
        if a.get("name") not in (*ARM, GRIP):
            actuators.remove(a)
        elif a.get("name") in ARM:
            a.set("kp", "650" if a.get("name") in ARM[:4] else "220")
    eq = root.find("equality")
    # Locking the torso removes MuJoCo's dynamic parent filter at this joint.
    ET.SubElement(
        root.find("contact"), "exclude", body1="torso_body_link", body2="right_shoulder_pitch_link"
    )
    eq.remove(eq.find("joint[@joint1='left_gripper_front_joint']"))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "rgba", haze=".15 .18 .2 1")
    ET.SubElement(
        root.find("asset"),
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".23 .28 .31",
        rgb2=".15 .18 .2",
        width="64",
        height="384",
    )
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    ET.SubElement(
        visual, "headlight", ambient=".42 .42 .42", diffuse=".48 .48 .48", specular=".12 .12 .12"
    )
    ET.SubElement(world, "light", pos=".6 -.7 2.6", dir="-.1 .2 -1", diffuse=".68 .67 .64")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .05", rgba=".25 .30 .33 1")
    box(world, "worktop", (0.31, -0.19, TABLE - 0.022), (0.20, 0.255, 0.022), ".72 .70 .61")
    for i, x in enumerate((0.145, 0.475)):
        for k, y in enumerate((0.03, -0.41)):
            box(world, f"post_{i}_{k}", (x, y, 0.318), (0.018, 0.018, 0.317), ".20 .26 .28")
    for name, (x, y) in BINS.items():
        color = ".10 .50 .57" if name == "left" else ".86 .46 .12"
        box(world, name, (x, y, TABLE + 0.002), (0.064, 0.088, 0.002), color)
        for sign in [-1, 1]:
            box(
                world,
                f"{name}_x{sign}",
                (x + 0.062 * sign, y, TABLE + 0.012),
                (0.002, 0.088, 0.012),
                color,
            )
            box(
                world,
                f"{name}_y{sign}",
                (x, y + 0.086 * sign, TABLE + 0.012),
                (0.060, 0.002, 0.012),
                color,
            )
    if movable:
        # Kinematic workcell fixture. MuJoCo updates contacts and the broad phase
        # for each pose, including when a tray slides during transport.
        for name, (x, y) in BINS.items():
            body = ET.SubElement(
                world, "body", name=name + "_tray", pos=vec((x, y, 0)), mocap="true"
            )
            for suffix in ("", "_x-1", "_x1", "_y-1", "_y1"):
                g = world.find(f"geom[@name='{name + suffix}']")
                local = np.fromstring(g.get("pos"), sep=" ") - [x, y, 0]
                g.set("pos", vec(local))
                world.remove(g)
                body.append(g)
    for name, color in COLORS.items():
        b = ET.SubElement(world, "body", name=name)
        ET.SubElement(b, "freejoint", name=name)
        box(
            b,
            name,
            (0, 0, 0),
            (HALF,) * 3,
            color,
            mass="0.045",
            friction="1 .005 .0001",
            solref=".005 1",
            condim="4",
        )
    camera(world, "overview", (1.19, -1.14, 1.54), (0.085, -0.125, 1.0), 44)
    camera(world, "table", (0.91, -0.23, 1.17), (0.245, -0.19, 0.714), 35)
    camera(world, "overhead", EYE, (*EYE[:2], TABLE), FOV, (0, 1, 0))
    camera(world, "servo", (2.65, -0.19, 2.47), (0.25, -0.19, 0.67), 8.6)
    wrist = world.find(".//body[@name='right_wrist_roll_link']")
    camera(wrist, "wrist", (0.076, 0, -0.167), (-0.0285, 0, -0.235), 72, (-1, 0, 0))
    if customize is not None:
        customize(world, root.find("asset"))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
