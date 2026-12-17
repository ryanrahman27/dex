"""A separately authored path-traced test fixture. Geometry units are millimetres."""

import math
from pathlib import Path

import mitsuba as mi
import numpy as np

mi.set_variant("cuda_ad_rgb")
T = mi.ScalarTransform4f


def translate(x, y, z):
    return T.translate([float(x), float(y), float(z)])


def spin(theta):
    return T.rotate([0, 0, 1], math.degrees(theta))


def rgb(value):
    return {"type": "rgb", "value": value}


def paint(color, rough=0.26):
    return mi.load_dict(
        {
            "type": "roughplastic",
            "distribution": "ggx",
            "alpha": rough,
            "diffuse_reflectance": rgb(color),
        }
    )


def alloy(rough=0.21):
    return mi.load_dict(
        {"type": "roughconductor", "material": "Al", "distribution": "ggx", "alpha": rough}
    )


def box(x, y, z, w, d, h, finish, angle=0):
    return {
        "type": "cube",
        "to_world": translate(x, y, z) @ spin(angle) @ T.scale([w / 2, d / 2, h / 2]),
        "bsdf": finish,
    }


def ring(z, r, h, finish, x=0.0, y=0.0):
    trans = translate(x, y, z)
    return [
        {"type": "cylinder", "p0": [x, y, z], "p1": [x, y, z + h], "radius": r, "bsdf": finish},
        {
            "type": "disk",
            "to_world": trans @ translate(0, 0, h) @ T.scale([r, r, 1]),
            "bsdf": finish,
        },
        {
            "type": "disk",
            "to_world": trans @ T.rotate([1, 0, 0], 180) @ T.scale([r, r, 1]),
            "bsdf": finish,
        },
    ]


def group(shapes):
    return dict(type="shapegroup", **{f"s{i}": g for i, g in enumerate(shapes)})


def instance(name):
    return {"type": "instance", "group": {"type": "ref", "id": name}}


def softbox(pos, center, w, h, power):
    m = T.look_at(origin=pos, target=center, up=[0, 0, 1])
    return {
        "type": "rectangle",
        "to_world": m @ T.scale([w / 2, h / 2, 1]),
        "emitter": {"type": "area", "radiance": rgb(power)},
    }


def sensor(px, hero):
    if hero:
        origin, target, up, fov = [142, -16, 198], [0, 0, 33], [0, 0, 1], 36
    else:
        origin, target, up, fov = (
            [0, 0, 185],
            [0, 0, 0],
            [0, 1, 0],
            math.degrees(2 * math.atan(10 / 26)),
        )
    return {
        "type": "perspective",
        "to_world": T.look_at(origin=origin, target=target, up=up),
        "fov": fov,
        "film": {"type": "hdrfilm", "width": px, "height": px, "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": 16},
    }


class Studio:
    """Map true rigid transforms to the renderer. Only RGB crosses into inference."""

    def __init__(self, radius=0.022, pixels=96, hero=False, warm=False):
        r = radius * 1000
        silver = alloy(0.27)
        chrome = alloy(0.105)
        dark = paint([0.014, 0.018, 0.024], 0.29)
        resin = paint([0.048, 0.061, 0.070])
        ivory = paint([0.72, 0.68, 0.55], 0.18)
        rubber = paint([0.008, 0.009, 0.010], 0.51)
        field = paint([0.32, 0.34, 0.34] if warm else [0.075, 0.107, 0.119])
        ink = paint([0.75, 0.76, 0.72], 0.38)
        plate = [
            box(0, 0, -18, 2000, 2000, 10, dark),
            box(0, 0, 1, 220, 176, 23, resin),
            box(0, 0, 13, 210, 166, 1, field),
        ]
        plate += (
            ring(13.5, 44, 1.3, chrome)
            + ring(14.8, 43.4, 0.8, silver)
            + ring(15.6, 42.2, 1.5, dark)
        )
        plate += ring(17.1, 30, 0.3, resin) + ring(17.4, 29.6, 0.25, dark)
        for i in range(61):
            a = (i - 30) * math.pi / 36
            w, d = (6.0, 0.69) if i % 5 == 0 else (2.85, 0.29)
            plate.append(
                box(
                    (40 - w / 2) * math.cos(a),
                    (40 - w / 2) * math.sin(a),
                    17.17,
                    w,
                    d,
                    0.14,
                    ink,
                    a,
                )
            )
        for i in range(4):
            x = 57 if i & 1 else -57
            y = 51 if i & 2 else -51
            plate += (
                ring(13.5, 4, 0.2, dark, x, y)
                + ring(13.7, 3.6, 0.8, silver, x, y)
                + ring(14.5, 3.0, 0.2, chrome, x, y)
            )
            for j in range(2):
                plate.append(box(x, y, 14.76, 4.4, 0.8, 0.12, dark, i * 0.72 + j * math.pi / 2))
        for i in range(14):
            plate.append(box(-61, 3.4 * i - 22, 13.6, 12, 1.4, 0.21, dark))
        for i in range(3):
            plate += (
                ring(13.5, 6.0, 2.0, dark, 60, 19 * i - 19)
                + ring(15.5, 5.0, 1.0, silver, 60, 19 * i - 19)
                + ring(16.5, 3.9, 1.0, resin, 60, 19 * i - 19)
            )
        rotor = (
            ring(18, r + 3, 4, silver)
            + ring(22, r + 2.4, 1.5, dark)
            + ring(23.5, r - 0.62, 29, resin)
        )
        for i in range(80):
            a = i * math.pi / 40
            rotor.append(
                box((r - 0.53) * math.cos(a), (r - 0.53) * math.sin(a), 38, 1.06, 0.77, 27, dark, a)
            )
        rotor += (
            ring(52.5, r - 0.2, 1.7, chrome)
            + ring(54.2, r - 0.6, 1.2, silver)
            + ring(55.4, r - 1.3, 1.0, dark)
        )
        rotor += ring(56.4, 0.32 * r, 4.7, ivory)
        rotor.append(box(0.35 * r, 0, 58.8, 1.12 * r, 0.32 * r, 4.8, ivory))
        rotor += ring(56.4, 0.16 * r, 4.8, ivory, 0.91 * r, 0)
        rotor += ring(61.1, 0.17 * r, 0.6, silver) + ring(61.7, 0.132 * r, 0.3, chrome)
        finger = [
            box(0, 0, 40, 17, 12, 21, rubber),
            box(0, 10.8, 49, 20, 11.6, 41, silver),
            box(0, 18, 56, 22, 5, 28, resin),
            box(0, 27, 63, 22, 15, 14, field),
            box(0, 37, 63, 23, 6, 15, silver),
            box(0, 46, 67, 24, 12, 19, dark),
            box(0, 69, 67, 20, 34, 13, silver),
            box(0, 91, 67, 26, 10, 20, resin),
        ]
        for i in [-1, 1]:
            finger.append(box(i * 7, 69, 73.6, 2, 34, 0.2, dark))
        for i in (-1, 1):
            finger += ring(69.5, 2.4, 0.45, dark, 5.2 * i, 11) + ring(
                69.95, 1.9, 0.46, chrome, 5.2 * i, 11
            )
            finger.append(box(5.2 * i, 11, 70.45, 2.5, 0.44, 0.1, rubber, 0.5 * i))
        for i in range(6):
            finger.append(box(0, 22 + 2 * i, 70.09, 17, 0.65, 0.19, dark))
        for j in range(7):
            finger.append(box(0, -5.94, 32 + 2.6 * j, 16, 0.13, 0.58, resin))
        desc = {
            "type": "scene",
            "integrator": {"type": "path", "max_depth": 5},
            "environment": {"type": "constant", "radiance": rgb([0.31, 0.34, 0.36])},
            "key": softbox(
                [-83, -55, 190],
                [0, 0, 40],
                128,
                134,
                [6.0, 5.85, 5.5] if not warm else [8.0, 5.0, 3.0],
            ),
            "rim": softbox([16, 106, 136], [0, 0, 40], 164, 26, [5.0, 7.0, 9.5]),
            "edge": softbox([176, -40, 75], [0, 0, 40], 48, 125, [5.8, 4.8, 3.9]),
            "sensor": sensor(pixels, hero),
            "base": group(plate),
            "face": group(rotor),
            "pad": group(finger),
            "fixed": instance("base"),
            "dial": instance("face"),
            "left": instance("pad"),
            "right": instance("pad"),
        }
        self.scene = mi.load_dict(desc)
        self.params = mi.traverse(self.scene)
        self.params.keep(["dial.to_world", "left.to_world", "right.to_world"])

    def frame(self, theta, yaw, gap, spp=32, seed=0):
        self.params["dial.to_world"] = spin(theta)
        for name, a in (("left", yaw), ("right", yaw + math.pi)):
            self.params[name + ".to_world"] = spin(a) @ translate(0, 1000 * gap + 6, 0)
        self.params.update()
        frame = mi.render(self.scene, spp=spp, seed=seed).numpy()
        return np.uint8(255.0 * np.clip(frame, 0.0, 1.0) ** (1 / 2.2))


if __name__ == "__main__":
    import argparse

    from PIL import Image

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for hero in (False, True):
        studio = Studio(pixels=512, hero=hero)
        for i, v in enumerate([-0.53, 1.23]):
            im = studio.frame(v, 0.28 + 0.55 * i, 0.029 - i * 0.007, spp=64, seed=i)
            Image.fromarray(im).save(a.out / f"view-{int(hero)}-{i}.png")
            print("RENDER", hero, i, im.mean(), flush=True)
