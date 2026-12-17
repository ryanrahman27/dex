"""Twin transport displays flank the physical center mixer in the DJ scene."""

import numpy as np

from taku_live.joint_policy import rz


def decks(stage):
    stage.platters = []
    for sign, tint in ((-1, "teal"), (1, "light")):
        base = "/World/Studio/" + ("Left" if sign < 0 else "Right")
        stage.group(base, (0.333, -0.2 + sign * 0.392, 0.650))

        def part(p, size, col, r=None, base=base):
            return stage.shape(base, p, size, col, r)

        for z, s, c in [
            (0.009, 0.009, "ink"),
            (0.024, 0.014, "graphite"),
            (0.039, 0.002, "steel"),
            (0.042, 0.002, "ink"),
        ]:
            part((0, 0, z), (0.204, 0.175, s), c)
        for i in (-1, 1):
            part((0, i * 0.171, 0.045), (0.202, 0.001, 0.001), "steel")
            for j in (-1, 1):
                part((i * 0.196, j * 0.163, 0.045), (0.003, 0.001), "steel")
        for z, w, h, c in [
            (0.047, 0.139, 0.003, "graphite"),
            (0.051, 0.134, 0.002, "steel"),
            (0.054, 0.131, 0.001, tint),
            (0.057, 0.129, 0.003, "ink"),
            (0.061, 0.122, 0.002, "graphite"),
            (0.063, 0.115, 0.001, "steel"),
            (0.065, 0.114, 0.001, "ink"),
            (0.0663, 0.042, 0.00025, tint),
            (0.0667, 0.039, 0.00025, "ink"),
            (0.067, 0.006, 0.002, "steel"),
        ]:
            part((-0.012, 0, z), (w, h), c)
        rotor = base + "/Rotor"
        stage.platters.append(stage.group(rotor, (-0.012, 0, 0.066)).AddRotateZOp())
        for k in range(72):
            a = 2 * np.pi * k / 72
            for dist, width in [(0.118, 0.0016), (0.109, 0.0027 if k % 6 == 0 else 0.0)]:
                if width:
                    stage.shape(
                        rotor,
                        (dist * np.cos(a), dist * np.sin(a), 0.0002),
                        (width, 0.00062, 0.0003),
                        "steel" if k % 6 else tint,
                        rz(a),
                    )
        stage.shape(rotor, (0.087, 0, 0.001), (0.018, 0.002, 0.0003), tint)
        stage.shape(rotor, (0.028, 0, 0.001), (0.006, 0.002, 0.0003), "ivory")
        part((0.161, 0, 0.046), (0.031, 0.126, 0.001), "navy")
        part((0.161, 0, 0.047), (0.027, 0.122, 0.001), "ink")
        for k in range(64):
            amp = 0.004 + 0.016 * abs(np.sin(13 * k + 0.2 * sign) * np.cos(0.23 * k))
            part(
                (0.161, (k - 31.5) * 0.00365, 0.0485),
                (amp, 0.0011, 0.0002),
                tint if k < 36 else "steel",
            )
        part((0.161, 0.015, 0.049), (0.026, 0.00055, 0.0003), "ivory")
        for k in range(8):
            y = (k - 3.5) * 0.031
            part((-0.174, y, 0.046), (0.014, 0.014, 0.002), "steel")
            part((-0.174, y, 0.050), (0.0128, 0.0128, 0.003), tint if k in (1, 4) else "navy")
        for y in (-0.148, 0.148):
            for x in (-0.164, -0.125, -0.083, 0.085, 0.125, 0.164):
                part((x, y, 0.052), (0.012, 0.008), "steel")
                part((x, y, 0.061), (0.010, 0.002), "ink")
                part((x + 0.006, y, 0.064), (0.0026, 0.00055, 0.0004), "ivory")
    # Meter strip in front of the mixer.
    for j in range(2):
        for k in range(22):
            stage.shape(
                "/World/Studio",
                (0.504 + j * 0.011, -0.35 + 0.014 * k, 0.655),
                (0.003, 0.005, 0.001),
                "teal" if k < 12 else "light" if k < 17 else "ink",
            )
