"""Simulation-only sensor rig. The policy receives image requests, never lens transforms."""

from pathlib import Path

import numpy as np
from PIL import Image
from rgb_domain import mount, survey, vary

from dex.joint_vision import Lens


def decorate(stage, seed, booth=False):
    from pxr import UsdShade
    from stage import xyz

    style = stage.layout.style
    rng = np.random.default_rng(90851 + seed)
    vary(stage, rng, style)
    if style in ("gallery", "loft", "prototype"):
        bright = style == "gallery"
        for name, col in [
            ("wall", (0.4, 0.44, 0.46) if bright else (0.052, 0.09, 0.121)),
            ("slate", (0.091, 0.117, 0.15) if bright else (0.033, 0.045, 0.036)),
            ("wood", (0.23, 0.15, 0.07) if bright else (0.133, 0.064, 0.025)),
            ("navy", (0.02, 0.063, 0.080)),
            ("ink", (0.005, 0.008, 0.012)),
        ]:
            mat = UsdShade.Shader(stage.s.GetPrimAtPath("/World/Looks/" + name + "/Surface"))
            mat.GetInput("diffuseColor").Set(xyz(col))
        for i in range(9):
            stage.shape(
                "/World/Room",
                (-1.15, -1.45 + i * 0.32, 1.27),
                (0.025, 0.156, 1.27),
                "wall" if bright else "navy",
            )
            stage.shape(
                "/World/Room",
                (-1.121, -1.45 + i * 0.32, 1.62),
                (0.004, 0.002, 0.64),
                "teal" if bright else "light",
            )
        for h in (0.77, 1.95):
            stage.shape("/World/Room", (-1.08, 0, h), (0.08, 1.6, 0.024), "wood")
        for i in range(16):
            h = rng.uniform(0.06, 0.16)
            stage.shape(
                "/World/Room",
                (-1.05, 0.10 + i * 0.045, 0.795 + h),
                (0.052, 0.018, h),
                rng.choice(["steel", "navy", "slate", "wood"]),
            )
        if booth:
            return
        for sign in (-1, 1):
            stage.shape(
                "/World/Room", (0.446, sign * 0.4 - 0.2, 0.661), (0.116, 0.07, 0.011), "wall"
            )
            for i in range(5):
                stage.shape(
                    "/World/Room",
                    (0.38 + 0.03 * i, sign * 0.4 - 0.2, 0.683),
                    (0.009, 0.012),
                    "steel",
                )
            stage.shape(
                "/World/Room", (0.52, sign * 0.4 - 0.2, 0.677), (0.002, 0.06, 0.002), "teal"
            )
        stage.shape("/World/Room", (0.6, -0.21, 0.654), (0.11, 0.20, 0.004), "wall")
        for i in range(8):
            stage.shape(
                "/World/Room",
                (0.585, -0.35 + 0.04 * i, 0.66),
                (0.082, 0.016, 0.003),
                "slate" if i % 2 else "navy",
            )
        if bright:
            stage.s.GetPrimAtPath("/World/Bounce").GetAttribute("inputs:intensity").Set(3250.0)


class Rig:
    def __init__(self, app, stage, arm, seed, out):
        from sensor import Camera

        self.arm = arm
        self.rng = np.random.default_rng(seed + 749)
        self.camera = Camera(app, stage, 160, 160, depth=False)
        self.survey = survey(self.rng)
        self.mount = mount(self.rng)
        self.camera.look(self.survey)
        self.root = Path(out) / "rgb"
        self.root.mkdir(parents=True, exist_ok=True)
        self.count = 0
        self.index = None
        self.previous_view = None

    def capture(self, view, lens):
        # Replicator can deliver the previous render product after switching lenses.
        # Discard that frame on every switch, including dashboard-only surveys.
        if not getattr(self, "fast", False) or self.previous_view != view:
            self.camera.read(lens, frames=2)
        image, depth = self.camera.read(lens, frames=3)
        self.previous_view = view
        assert depth is None
        return image

    def overview(self):
        """Read the booth without changing the policy's frame index or noise stream."""
        return self.capture("survey", self.survey)

    def __call__(self, view, q):
        if view == "hand":
            p, r = self.arm.pose(q)
            lens = Lens(p + r @ self.mount.origin, r @ self.mount.rotation, self.mount.tangent)
        elif view == "survey":
            lens = self.survey
        else:
            raise ValueError("Unknown view")
        image = self.capture(view, lens)
        self.count += 1
        image = np.clip(image.astype(float) + self.rng.normal(0, 2.4, image.shape), 0, 255).astype(
            np.uint8
        )
        self.index = f"{self.count:04d}-{view}.jpg"
        Image.fromarray(image).save(self.root / self.index, quality=94)
        return image
