"""MuJoCo 4 transfer rig. The selector hinge is passive. Only three hand motors are driven."""

import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .rotary import Rotary

DESIGNS = {
    "graphite": (0.022, 1.1, ".09 .12 .14", ".81 .79 .67"),
    "ceramic": (0.018, 0.65, ".81 .77 .62", ".12 .10 .09"),
    "brass": (0.025, 0.85, ".065 .047 .04", ".79 .57 .26"),
}


def triple(*values):
    return " ".join(str(x) for x in values)


def fixture(design, designs=DESIGNS):
    r, mu, face, handle = designs[design]
    root = ET.fromstring(f"""
    <mujoco model="Selector transfer">
      <compiler angle="radian"/>
      <option timestep="{1 / 240}" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <visual>
        <global offwidth="800" offheight="600"/>
        <quality shadowsize="2048" offsamples="4" numslices="80"/>
        <headlight ambient=".28 .29 .30" diffuse=".48 .48 .48" specular=".23 .23 .23"/>
        <map znear=".005" zfar="4"/>
      </visual>
      <default><geom contype="0" conaffinity="0" friction="{mu} .005 .0001"
        solref=".009 1" solimp=".9998 .9999 .001 .5 2"/></default>
      <asset>
        <material name="alloy" rgba=".57 .61 .62 1" specular=".84" shininess=".52"/>
        <material name="face" rgba="{face} 1" specular=".19"/>
        <material name="handle" rgba="{handle} 1"/>
        <material name="graphite" rgba=".059 .07 .08 1"/>
        <material name="paper" rgba=".86 .85 .81 1"/>
        <material name="case" rgba=".19 .25 .28 1" specular=".38"/>
      </asset>
      <worldbody>
        <light pos="-.14 -.08 .32" dir=".3 .2 -1" diffuse=".62 .61 .57" specular=".48 .46 .41"/>
        <camera name="eye" pos="0 0 .185" fovy="{math.degrees(2 * math.atan(10 / 26))}"/>
        <camera name="view" pos=".04 -.14 .224" xyaxes=".14 .04 0 -.052 .182 .146" fovy="29"/>
        <geom type="box" size=".35 .26 .006" pos="0 0 .006" material="case"/>
        <geom type="cylinder" size=".044 .001" pos="0 0 .013" material="alloy"/>
        <geom type="cylinder" size=".042 .0013" pos="0 0 .0153" material="graphite"/>
      </worldbody>
      <actuator>
        <position joint="yaw" kp="2" kv=".056" forcerange="-.45 .45"/>
        <position joint="left" kp="540" kv="7" forcerange="-10 10"/>
        <position joint="right" kp="540" kv="7" forcerange="-10 10"/>
      </actuator>
    </mujoco>""")
    base = root.find("worldbody")

    def geom(parent, kind, xyz, size, material, angle=0, **attrs):
        ET.SubElement(
            parent,
            "geom",
            type=kind,
            pos=triple(*xyz),
            size=triple(*size),
            material=material,
            euler=triple(0, 0, angle),
            **attrs,
        )

    def link(parent, name, xyz, mass, inertia, axis, kind="hinge", **attrs):
        body = ET.SubElement(parent, "body", name=name, pos=triple(*xyz))
        ET.SubElement(body, "inertial", pos="0 0 0", mass=str(mass), diaginertia=triple(*inertia))
        ET.SubElement(body, "joint", name=name, type=kind, axis=axis, **attrs)
        return body

    for i in range(-30, 31):
        a = math.pi * i / 36
        w = 0.003 if i % 5 == 0 else 0.0014
        geom(
            base,
            "box",
            ((0.04 - w) * math.cos(a), (0.04 - w) * math.sin(a), 0.0167),
            (w, 0.00026, 0.0001),
            "paper",
            a,
        )
    for i in range(4):
        x, y = 0.06 * (-1 if i < 2 else 1), 0.048 * (-1 if i % 2 else 1)
        geom(base, "cylinder", (x, y, 0.013), (0.0031, 0.001), "alloy")
        geom(base, "box", (x, y, 0.0141), (0.002, 0.00036, 0.0001), "graphite", i * 0.64)
    yaw = link(
        base, "yaw", (0, 0, 0.04), 0.2, (0.0004, 0.0004, 0.0005), "0 0 1", range="-3.054 3.054"
    )
    for name, k in (("left", 1), ("right", -1)):
        finger = link(
            yaw, name, (0, k * 0.04, 0), 0.046, (0.00001,) * 3, "0 1 0", "slide", range="-.025 .025"
        )
        geom(
            finger,
            "box",
            (0, 0, 0),
            (0.0085, 0.006, 0.0105),
            "graphite",
            contype="1",
            conaffinity="1",
        )
        geom(finger, "box", (0, k * 0.011, 0.009), (0.01, 0.006, 0.0205), "alloy")
        geom(finger, "box", (0, k * 0.022, 0.019), (0.011, 0.005, 0.0105), "case")
        geom(finger, "box", (0, k * 0.034, 0.021), (0.01, 0.007, 0.006), "alloy")
        for j in (-1, 1):
            geom(finger, "cylinder", (j * 0.0055, k * 0.011, 0.0296), (0.0016, 0.0002), "graphite")
        for j in range(5):
            geom(
                finger,
                "box",
                (0, k * (0.0178 + j * 0.002), 0.0296),
                (0.009, 0.00036, 0.0002),
                "graphite",
            )
    cap = link(
        base,
        "dial",
        (0, 0, 0.04),
        0.095,
        (0.00004, 0.00004, 0.000065),
        "0 0 1",
        damping=".0014",
        range="-3.054 3.054",
    )
    ET.SubElement(
        cap, "geom", type="sphere", size=str(r), rgba="0 0 0 0", contype="1", conaffinity="1"
    )
    for width, z, h, finish in [
        (r + 0.003, -0.018, 0.003, "alloy"),
        (r - 0.00034, 0, 0.015, "face"),
        (r, 0.015, 0.0008, "alloy"),
        (r * 0.9, 0.016, 0.00035, "face"),
        (r * 0.35, 0.018, 0.0021, "handle"),
    ]:
        geom(cap, "cylinder", (0, 0, z), (width, h), finish)
    for i in range(64):
        a = math.pi * i / 32
        geom(
            cap,
            "box",
            ((r - 0.00038) * math.cos(a), (r - 0.00038) * math.sin(a), 0),
            (0.00038, 0.00045, 0.013),
            "face",
            a,
        )
    geom(cap, "box", (0.36 * r, 0, 0.0186), (0.63 * r, 0.166 * r, 0.0023), "handle")
    return root


def model(design):
    root = fixture(design)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def rollout(
    design,
    start,
    goal,
    noise=0,
    seed=42,
    on_frame=None,
    blind=False,
    kick=0.0,
    shift=False,
    locate=False,
):
    m = model(design)
    if shift:
        m.camera("eye").pos[:2] = -0.003, 0.004
    d = mj.MjData(m)
    d.qpos[3] = math.radians(start)
    mj.mj_forward(m, d)
    policy = Rotary(locate=locate)
    rng = np.random.default_rng(seed)
    estimates = []
    with mj.Renderer(m, 96, 96) as eye:
        for t in range(48):
            eye.update_scene(d, camera="eye")
            rgb = eye.render()
            if blind:
                rgb.fill(0)
            if noise:
                rgb = np.clip(rgb + rng.normal(0, noise, rgb.shape), 0, 255).astype(np.uint8)
            gap = 0.034 + (d.qpos[1] - d.qpos[2]) / 2
            if t < 42:
                yaw, grip, estimate = policy.act(rgb, math.radians(goal), d.qpos[0], d.qvel[0], gap)
                d.ctrl[:] = yaw, -grip, grip
                estimates.append(abs(estimate - d.qpos[3]))
            if on_frame:
                on_frame(m, d, rgb, t, math.degrees(estimate), gap)
            if t == 20 and kick:
                d.qvel[3] += kick if start > goal else -kick
            mj.mj_step(m, d, nstep=8)
    actual = math.degrees(d.qpos[3])
    clearance = 0.034 + (d.qpos[1] - d.qpos[2]) / 2 - DESIGNS[design][0]
    return {
        "start": start,
        "goal": goal,
        "actual": round(actual, 2),
        "clearance_mm": round(float(1000 * clearance), 2),
        "mean_read_error": round(math.degrees(np.mean(estimates)), 2),
        "passed": bool(abs(actual - goal) <= 5 and abs(d.qvel[3]) < 0.1 and clearance > 0.002),
    }
