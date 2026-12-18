"""Isaac RTX image-plane range and RGB from a calibrated pinhole camera."""

import numpy as np
import omni.replicator.core as rep
from pxr import Gf, UsdGeom
from stage import quat


class Camera:
    def __init__(self, app, stage, width, height, depth=True, path="/World/Lens"):
        self.app = app
        self.aspect = width / height
        self.cam = c = UsdGeom.Camera.Define(stage.s, path)
        self.p = c.AddTranslateOp()
        self.r = c.AddOrientOp()
        c.CreateClippingRangeAttr(Gf.Vec2f(0.002, 25))
        c.CreateHorizontalApertureAttr(36.0)
        c.CreateVerticalApertureAttr(36.0 / self.aspect)
        self.focal = c.CreateFocalLengthAttr(32.0)
        self.rp = rep.create.render_product(path, (width, height))
        self.rgb = self.attach("rgb")
        self.depth = self.attach("distance_to_image_plane") if depth else None

    def attach(self, name):
        a = rep.AnnotatorRegistry.get_annotator(name)
        a.attach([self.rp])
        return a

    def look(self, lens):
        self.p.Set(Gf.Vec3d(*lens.origin.tolist()))
        self.r.Set(quat(lens.rotation))
        self.focal.Set(float(18 / (self.aspect * lens.tangent)))

    def read(self, lens, frames=4):
        self.look(lens)
        rep.orchestrator.step(rt_subframes=frames, delta_time=0.0, pause_timeline=True)
        return np.ascontiguousarray(
            self.rgb.get_data()[..., :3]
        ), self.depth.get_data().copy() if self.depth else None
