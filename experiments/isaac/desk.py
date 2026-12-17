"""Four passive controls. Only the Taku articulation ever receives position commands."""

import numpy as np

from taku_live.console_scene import FINISHES, TRAVEL
from taku_live.joint_policy import rz


def desk(stage):
    layout = stage.layout
    origin, axes = layout.origin, layout.axes
    path = "/World/Panel"
    stage.group(path, origin, axes)

    def shell(p, size, color, r=None, solid=False):
        return stage.shape(path, p, size, color, r, solid)

    radius, wp, wf, cp, cf = FINISHES[layout.style]
    shell((0, 0, -0.009), (0.150, 0.179, 0.016), "slate", solid=True)
    shell((0, 0, 0.008), (0.147, 0.175, 0.001), "navy")
    for side in (-1, 1):
        shell((side * 0.147, 0, -0.001), (0.0068, 0.18, 0.019), "wood")
        shell((side * 0.136, 0, 0.0095), (0.001, 0.176, 0.0008), "steel")
        for i in range(15):
            shell((side * 0.131, 0.015 + i * 0.009, 0.0096), (0.002, 0.003, 0.0008), "charcoal")
        for y in (-0.167, 0.167):
            shell((side * 0.128, y, 0.01), (0.003, 0.001), "steel")
            shell((side * 0.128, y, 0.0112), (0.002, 0.0004, 0.0001), "ink", rz(0.6))
    shell((0, 0, 0.0094), (0.00055, 0.174, 0.0005), "warm")
    shell((0, 0, 0.0094), (0.131, 0.00055, 0.0005), "warm")
    for name, w, color in [("patch", wp, cp), ("level", wf, cf)]:
        x, y = layout.centers[name]
        travel = TRAVEL[name] * 0.5
        shell((x, y, 0.010), (0.057, 0.073, 0.001), "charcoal")
        for sign in (-1, 1):
            shell((x + sign * 0.028, y, 0.012), (0.0012, 0.066, 0.0012), "steel")
            for i in range(21):
                mark = 0.0048 if i % 5 == 0 else 0.002
                shell(
                    (x + sign * 0.040, y + travel * (i * 0.1 - 1), 0.0112),
                    (mark, 0.00036, 0.0002),
                    "warm",
                )
        shell((x, y, 0.0116), (0.006, 0.068, 0.00045), "ink")
        p = origin + axes @ [x, y, 0]
        b = stage.body(
            name,
            p + axes[:, 1] * layout.initial[name],
            axes,
            layout.mass,
            (0.00002, 0.00002, 0.000024),
            (0, 0, 0.033),
        )
        stage.joint(name, None, p, axes, "Y", (-travel, travel), 0, layout.drag)
        stage.shape(b, (0, 0, 0.019), (0.016, 0.009, 0.007), "ink")
        stage.shape(b, (0, 0, 0.025), (0.018, w - 0.003, 0.004), "steel")
        length = 0.021 if name == "patch" else 0.024
        if (layout.style == "prototype" and name == "patch") or (
            layout.style == "gallery" and name == "level"
        ):
            stage.shape(b, (0, 0, 0.041), (w, 0.015), color, solid=True)
            stage.shape(b, (0, 0, 0.056), (w * 0.78, 0.0004), "graphite")
        else:
            stage.shape(b, (0, 0, 0.041), (length, w, 0.015), color, solid=True)
            stage.shape(
                b,
                (0, 0, 0.056),
                (length - 0.003, w - 0.002, 0.0004),
                "slate" if color == "navy" else color,
            )
            for k in range(-3, 4):
                stage.shape(
                    b,
                    (0, k * w * 0.215, 0.0566),
                    (length - 0.004, 0.00055, 0.00032),
                    "graphite" if k == 0 else color,
                )
        if layout.style == "loft":
            for sign in (-1, 1):
                stage.shape(
                    b, (sign * (length - 0.004), 0, 0.0568), (0.0025, w * 0.89, 0.0009), "graphite"
                )
        if name == "patch":
            stage.shape(b, (0, 0.038, 0.0158), (0.013, 0.029, 0.002), "brass", solid=True)
            for k in range(-3, 4):
                stage.shape(b, (k * 0.0035, 0.058, 0.0179), (0.001, 0.008, 0.00018), "ivory")
            for sign in (-1, 1):
                shell(
                    (x + sign * 0.018, y + 0.080, 0.016), (0.003, 0.011, 0.006), "steel", solid=True
                )
                shell(
                    (x, y + 0.080, 0.016 + sign * 0.005),
                    (0.015, 0.011, 0.0015),
                    "steel",
                    solid=True,
                )
            shell((x, y + 0.095, 0.016), (0.021, 0.002, 0.007), "ink", solid=True)
            shell((x, y + 0.080, 0.022), (0.014, 0.003, 0.001), "charcoal")
        else:
            for i in range(12):
                shell(
                    (x + 0.049, y - 0.057 + i * 0.010, 0.0114),
                    (0.0025, 0.0031, 0.0005),
                    "coral" if i > 9 else "brass" if i > 7 else "teal" if i < 5 else "steel",
                )
    x, y = layout.centers["key"]
    for z, w, c in [(0.012, 0.043, "graphite"), (0.015, 0.036, "steel"), (0.018, 0.032, "ink")]:
        shell((x, y, z), (w, 0.002), c)
    p = origin + axes @ [x, y, 0]
    key = stage.body("key", p, axes, 0.064, (0.00002, 0.00002, 0.000024), (0, 0, 0.031))
    stage.joint("key", None, p, axes, "Z", (-0.009, 0), 175, 3.5)
    stage.shape(key, (0, 0, 0.028), (0.022, 0.01), "charcoal", solid=True)
    cap = "coral" if layout.style != "night" else "brass"
    size = (
        (0.018, 0.018, 0.004) if layout.style in ("night", "prototype", "loft") else (0.025, 0.004)
    )
    stage.shape(key, (0, 0, 0.037), size, cap, solid=True)
    stage.shape(key, (0, 0, 0.041), (0.011, 0.0005), "ivory")
    stage.shape(key, (0, 0, 0.0415), (0.008, 0.0003), cap)
    for i in range(5):
        shell((x - 0.022 + i * 0.011, y - 0.057, 0.011), (0.0038, 0.0028, 0.0014), "ink")
        shell((x - 0.022 + i * 0.011, y - 0.057, 0.0125), (0.0026, 0.0016, 0.0002), "light")
    x, y = layout.centers["dial"]
    shell((x, y, 0.010), (0.057, 0.073, 0.001), "charcoal")
    shell((x, y, 0.013), (0.046, 0.002), "steel")
    shell((x, y, 0.015), (0.044, 0.0013), "graphite")
    for k in range(-30, 31):
        a = k * np.pi / 36
        w = 0.004 if k % 5 == 0 else 0.0014
        shell(
            (x + (0.042 - w) * np.cos(a), y + (0.042 - w) * np.sin(a), 0.0165),
            (w, 0.00027, 0.00019),
            "ivory",
            rz(a),
        )
    p = origin + axes @ [x, y, 0.04]
    b = stage.body(
        "dial", p, axes @ rz(layout.initial["dial"]), 0.095, (0.00004, 0.00004, 0.000065)
    )
    stage.joint("dial", None, p, axes, "Z", (-3.054, 3.054), 0, 0.0022, rotary=True)

    stage.shape(b, (0, 0, 0), (radius, 0.015), "graphite", solid=True)
    for w, z, h, finish in [
        (radius - 0.006, -0.018, 0.003, "steel"),
        (radius, 0.015, 0.0008, "steel"),
        (radius * 0.9, 0.016, 0.00035, "graphite"),
        (radius * 0.35, 0.018, 0.0021, "brass"),
    ]:
        stage.shape(b, (0, 0, z), (w, h), finish)
    teeth = 32 if layout.style in ("loft", "gallery") else 64
    for k in range(teeth):
        a = k * 2 * np.pi / teeth
        stage.shape(
            b,
            (radius * np.cos(a), radius * np.sin(a), 0),
            (0.00032, 0.00041, 0.013),
            "slate",
            rz(a),
        )
    if layout.style in ("loft", "gallery"):
        stage.shape(b, (0, 0, 0.0165), (radius * 0.85, 0.0003), "navy")
        stage.shape(b, (0, 0, 0.0169), (radius * 0.77, 0.0003), "graphite")
    stage.shape(b, (radius * 0.36, 0, 0.0186), (radius * 0.63, radius * 0.166, 0.0023), "ivory")
