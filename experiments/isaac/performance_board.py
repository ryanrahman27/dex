"""A compact two-channel controller. All input surfaces are passive PhysX bodies."""

from pathlib import Path

import numpy as np

from taku_live.console_performance import KNOBS, PANEL, PARTS, SLIDE, SLIDERS, kind
from taku_live.joint_policy import rz


def position(layout, seed, dual=False):
    rng = np.random.default_rng(seed + 9721)
    layout.origin = np.array(PANEL) + rng.uniform([-0.004, -0.004, -0.002], [0.004, 0.004, 0.002])
    if dual:
        layout.origin[1] -= PANEL[1]
    layout.axes = rz(rng.uniform(-0.014, 0.014))
    layout.centers = {k: np.asarray(v) for k, v in PARTS.items()}
    layout.initial = dict.fromkeys(PARTS, 0.0)
    layout.initial["cross"] = -SLIDE
    return layout


def plate(stage, base, xy, words, w, z=0.011):
    from PIL import Image, ImageDraw, ImageFont
    from pxr import Sdf, UsdGeom
    from set_design import printed

    font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    if not font.exists():
        return
    code = "dj_" + "".join(c for c in words if c.isalnum())
    dest = Path("runs/decals") / (code + ".png")
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        im = Image.new("RGB", (512, 96), (14, 22, 26))
        ImageDraw.Draw(im).text(
            (256, 46),
            words,
            font=ImageFont.truetype(str(font), min(78, 785 // len(words))),
            anchor="mm",
            fill=(236, 233, 215),
        )
        im.save(dest)
    x, y = xy
    h = w * 96 / 512
    node = UsdGeom.Mesh.Define(stage.s, base + "/text_" + code)
    node.CreatePointsAttr(
        [(x + h, y - w, z), (x + h, y + w, z), (x - h, y + w, z), (x - h, y - w, z)]
    )
    node.CreateFaceVertexCountsAttr([4])
    node.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    node.CreateSubdivisionSchemeAttr("none")
    uv = UsdGeom.PrimvarsAPI(node).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    printed(stage, node, dest, code, (1.0, 1.0, 1.0, 1.0))


def build(stage):
    panel = "/World/Panel"
    l = stage.layout
    stage.group(panel, l.origin, l.axes)

    mount = panel

    def shell(x, y, z, size, color, r=None, solid=False):
        return stage.shape(mount, (x, y, z), size, color, r, solid)

    wing = getattr(l, "wing", 0.0)
    shell(0, 0, -0.013, (0.137, 0.270 + wing, 0.015), "graphite", solid=True)
    shell(0, 0, 0.005, (0.135, 0.268 + wing, 0.003), "ink")
    for s, tint in [(-1, "teal"), (1, "light")]:
        shell(0, (0.266 + wing) * s, 0.002, (0.138, 0.005, 0.011), "wood")
        shell(0, (0.101 + wing) * s, 0.0082, (0.046, 0.0004, 0.0003), "steel")
        shell(0.127, (0.166 + wing) * s, 0.009, (0.001, 0.090, 0.0005), tint)
        for x in [-0.127, 0.126]:
            for y in [0.023, 0.252 + wing]:
                shell(x, y * s, 0.0085, (0.003, 0.0008), "steel")
                shell(x, y * s, 0.0094, (0.0004, 0.0023, 0.0001), "ink", rz(0.56))
        for i in range(12):
            shell(
                -0.040 + i * 0.007,
                s * 0.009,
                0.009,
                (0.002, 0.0035, 0.0005),
                "coral" if i == 11 else tint if i < 8 else "graphite",
            )
    for name, (x, y) in l.centers.items():
        if getattr(l, "modular", False):
            mount = panel + "/station_" + name
            stage.group(mount, np.zeros(3), np.eye(3))
        k = kind(name)
        side = name[-1]
        accent = "teal" if side == "A" else "light"
        p = l.origin + l.axes @ [x, y, 0.0]
        rot = l.axes
        size = getattr(l, "sizes", {}).get(name, 1.0)
        if k in KNOBS:
            jog = k == "jog"
            rad = 0.023 * size
            z = 0.040
            shell(x, y, 0.010, (0.080 if jog else 0.043, 0.0015), "steel")
            shell(x, y, 0.012, (0.078 if jog else 0.041, 0.0015), "ink")
            shell(x, y, 0.014, (0.074 if jog else 0.037, 0.0008), accent)
            shell(x, y, 0.015, (0.072 if jog else 0.035, 0.0006), "graphite")
            p = p + rot[:, 2] * z
            body = stage.body(name, p, rot, 0.104, (0.00008, 0.00008, 0.00015 if jog else 0.000065))
            stage.joint(
                name, None, p, rot, "Z", (-3.05, 3.05), 0, 0.0035 if jog else 0.0022, rotary=True
            )
            stage.shape(body, (0, 0, 0), (rad, 0.015), "graphite", solid=True)
            if jog:
                stage.shape(body, (0, 0, -0.021), (0.069, 0.0024), "ink", solid=True)
                for j in range(64):
                    a = j * np.pi / 32
                    d = 0.066
                    stage.shape(
                        body,
                        (d * np.cos(a), d * np.sin(a), -0.0182),
                        (0.003 if j % 4 == 0 else 0.0012, 0.00073, 0.00038),
                        accent if j % 4 == 0 else "steel",
                        rz(a),
                    )
                for radius in (0.058, 0.048, 0.038):
                    stage.shape(
                        body,
                        (0, 0, -0.01805 + (0.06 - radius) * 0.025),
                        (radius, 0.00011),
                        "navy" if radius != 0.048 else "ink",
                    )
                stage.shape(body, (0.047, 0, -0.0168), (0.015, 0.0018, 0.0004), accent)
                plate(stage, body, (-0.043, 0), side + "   VINYL", 0.024, -0.0168)
            else:
                for j in range(-10, 11):
                    a = np.pi * j / 22
                    shell(
                        x + 0.038 * np.cos(a),
                        y + 0.038 * np.sin(a),
                        0.0155,
                        (0.002, 0.00042, 0.00024),
                        "ivory",
                        rz(a),
                    )
                plate(stage, panel, (-0.046, y), "FILTER " + side, 0.024)
            for j in range(32):
                a = j * np.pi / 16
                stage.shape(
                    body,
                    (rad * np.cos(a), rad * np.sin(a), 0),
                    (0.00033, 0.00053, 0.013),
                    "slate",
                    rz(a),
                )
            for r, h, c in [
                (rad, 0.015, "steel"),
                (0.021, 0.016, "navy"),
                (0.018, 0.0166, "graphite"),
                (0.008, 0.018, "brass"),
            ]:
                stage.shape(body, (0, 0, h), (r, 0.0006), c)
            stage.shape(body, (0.008, 0, 0.019), (0.014, 0.0035, 0.002), "ivory")
        elif k in SLIDERS:
            shell(x, y, 0.009, (0.033, 0.064, 0.001), "charcoal")
            shell(x, y, 0.0102, (0.005, 0.059, 0.0003), "ink")
            for sign in (-1, 1):
                shell(x + sign * 0.027, y, 0.012, (0.0012, 0.059, 0.0012), "steel")
                for j in range(-5, 6):
                    shell(
                        x + sign * 0.023, y + j * 0.0066, 0.011, (0.0025, 0.0004, 0.00035), "ivory"
                    )
            body = stage.body(
                name,
                p + rot[:, 1] * l.initial[name],
                rot,
                0.069,
                (0.00002, 0.00002, 0.000024),
                (0, 0, 0.033),
            )
            stage.joint(name, None, p, rot, "Y", (-SLIDE, SLIDE), 0, 2.0)
            stage.shape(body, (0, 0, 0.021), (0.017, 0.011, 0.009), "ink")
            stage.shape(
                body, (0, 0, 0.041), (0.024 * size, 0.019 * size, 0.015), "steel", solid=True
            )
            stage.shape(body, (0, 0, 0.056), (0.021, 0.017, 0.0004), "steel")
            for j in (-1, 1):
                stage.shape(body, (0.020 * j, 0, 0.0566), (0.0025, 0.017, 0.00085), "graphite")
            stage.shape(body, (0, 0, 0.0567), (0.020, 0.0006, 0.00034), "graphite")
            if k == "cross":
                plate(stage, mount, (x - 0.037, y), "A    BLEND    B", 0.033)
            else:
                plate(stage, mount, (x + 0.036, y), "PITCH " + side, 0.024)
        else:
            shell(x, y, 0.010, (0.026, 0.026, 0.002), "navy")
            shell(x, y, 0.013, (0.024, 0.024, 0.0015), accent)
            shell(x, y, 0.015, (0.023, 0.023, 0.001), "ink")
            body = stage.body(name, p, rot, 0.064, (0.00002, 0.00002, 0.000024), (0, 0, 0.031))
            stage.joint(name, None, p, rot, "Z", (-0.009, 0), 175, 3.5)
            stage.shape(body, (0, 0, 0.028), (0.009, 0.01), "charcoal", solid=True)
            stage.shape(
                body,
                (0, 0, 0.037),
                (0.018 * size, 0.018 * size, 0.004),
                "coral" if k == "play" else "slate",
                solid=True,
            )
            stage.shape(body, (0, 0, 0.041), (0.012, 0.0005), accent)
            stage.shape(body, (0, 0, 0.0415), (0.009, 0.0003), "ink")
            if getattr(l, "modular", False):
                # Embossed transport symbols. The plate moves with its switch.
                if k == "play":
                    for j in range(9):
                        stage.shape(
                            body,
                            (0, (j - 4) * 0.0019, 0.042),
                            (0.010 - j * 0.0011, 0.001, 0.00035),
                            "ivory",
                        )
                elif k == "cue":
                    stage.shape(body, (0, 0, 0.042), (0.007, 0.007, 0.0004), "ivory")
                elif k == "loop":
                    for s in (-1, 1):
                        stage.shape(body, (0, s * 0.004, 0.042), (0.008, 0.0017, 0.0004), "ivory")
                else:
                    plate(stage, body, (0, 0), k.upper(), 0.017, 0.042)
            else:
                plate(stage, body, (0, 0), k.upper() + " " + side, 0.017, 0.042)
    mount = panel
    # Twin displays occupy the strip beyond the gripper work envelope.
    shell(0.168, 0, -0.009, (0.035, 0.268 + wing, 0.021), "graphite")
    for s, tag, tint in [(-1, "A", "teal"), (1, "B", "light")]:
        shell(0.166, s * (0.131 + wing / 2), 0.013, (0.030, 0.126 + wing / 2, 0.0012), "ink")
        plate(stage, panel, (0.167, s * (0.228 + wing)), "DECK " + tag, 0.023, 0.0148)
        for i in range(54 + int(wing / 0.0034)):
            y = s * 0.107 + (i - 26.5) * 0.0034
            h = 0.004 + 0.013 * abs(np.sin(i * 0.19 + s) * np.cos(i * 0.97))
            shell(0.166, y, 0.0148, (h, 0.0013, 0.0004), tint if i % 8 else "ivory")
