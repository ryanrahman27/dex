"""Read the pinned Taku asset hierarchy directly. No dynamics or inverse kinematics here."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TIP = np.array([-0.02852, 0, -0.247527])
OPEN = 0.034
POSTURE = {
    "folding_low_joint": -0.15,
    "folding_high_joint": 0.6,
    "waist_pitch_joint": -0.1,
    "head_pitch_joint": 0.24,
    "left_shoulder_roll_joint": 0.22,
}


def vec(e, key="pos"):
    return np.fromstring(e.get(key, "0 0 0"), sep=" ")


def turn(axis, angle):
    x, y, z = axis
    m = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * m + (1 - np.cos(angle)) * (m @ m)


def obj(path):
    import re

    raw = path.read_bytes()

    def lines(tag, dtype):
        return np.fromstring(
            b" ".join(re.findall(b"^" + tag + b" (.*)$", raw, re.MULTILINE)), dtype=dtype, sep=" "
        ).reshape(-1, 3)

    v = lines(b"v", np.float32)
    n = lines(b"vn", np.float32)
    f = b" ".join(re.findall(b"^f (.*)$", raw, re.MULTILINE))
    idx = np.fromstring(re.sub(rb"/[^\s]*", b"", f), dtype=np.int32, sep=" ").reshape(-1, 3) - 1
    if len(n) != len(v):
        n = None
    return v, idx, n


class Taku:
    def __init__(self, folder=Path("assets/dyna_taku"), *, side="right", dual=False):
        self.side, self.dual = side, dual
        self.root = ET.parse(folder / "taku.xml")
        self.meshes = {
            m.get("name"): folder / "assets" / m.get("file")
            for m in self.root.findall("asset/mesh")
        }
        self.links = []
        self.joints = []
        self.fixed = []
        self.visit(self.root.find("worldbody/body"), np.zeros(3), np.eye(3))
        self.axes = np.stack([vec(j, "axis") for j in self.joints])
        self.offsets = np.stack([vec(b) for b in self.links])
        self.limits = np.stack(
            [
                vec(self.root.find(f".//default[@class='{j.get('class')}']/joint"), "range")
                for j in self.joints
            ]
        )
        assert self.axes.shape == (9, 3)

    def visit(self, b, p, r):
        p = p + r @ vec(b)
        j = b.find("joint")
        if j is not None and j.get("name").startswith(self.side + "_"):
            self.links.append(b)
            self.joints.append(j)
        else:
            if self.dual and j is not None and j.get("name").startswith(("left_", "right_")):
                return
            if j is not None:
                r = r @ turn(vec(j, "axis"), POSTURE.get(j.get("name"), 0))
            if b.get("name") == "torso_body_link":
                self.base = (p, r)
            self.fixed.append((b, p, r))
        for child in b.findall("body"):
            self.visit(child, p, r)

    def forward(self, q, gap=OPEN):
        p, r = self.base
        links = []
        for axis, offset, theta in zip(self.axes, self.offsets, q[:7]):
            p = p + r @ offset
            r = r @ turn(axis, theta)
            links.append((p, r))
        for i, sign in ((7, -1), (8, 1)):
            links.append((p + r @ (self.offsets[i] + self.axes[i] * gap * sign), r))
        return links

    def pose(self, q):
        p, r = self.forward(q)[6]
        return p + r @ TIP, r

    def reset(self, seed, starts, origin):
        rng = np.random.default_rng(seed + 103)
        for _ in range(512):
            q = starts[rng.integers(len(starts))].astype(float) + rng.uniform(-0.01, 0.01, 7)
            p, _r = self.pose(q)
            if p[2] > 0.787 and p[1] > origin[1] + 0.106:
                return q
        raise ValueError("No clear starting pose")
