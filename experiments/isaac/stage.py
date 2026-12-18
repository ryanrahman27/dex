"""USD construction, materials and native PhysX mechanisms for the signal desk."""

import numpy as np
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdShade, Vt
from pxr import UsdPhysics as P
from taku import OPEN, TIP, obj, vec

from taku_live.joint_vision import unit

# Albedo swatches are sRGB, converted to linear for UsdPreviewSurface.
COLORS = {
    "photo_white": "e1e1d8",
    "head_warm": "dfdad0",
    "photo_black": "222328",
    "photo_gray": "c9cbc6",
    "photo_green": "4e6c66",
    "chest_logo": "e1e1d8",
    "upper_arm_gray": "9c9e9c",
    "connector_silver": "afb5ba",
    "dynaclaw_green": "677775",
    "dynaclaw_black": "17191b",
    "dynaclaw_aluminum": "aaaeb1",
    "emergency_stop_red": "b93619",
    "steel": "b4b9bc",
    "brass": "da9751",
    "wood": "8e5130",
    "slate": "34444a",
    "navy": "1e2b31",
    "charcoal": "252527",
    "graphite": "303234",
    "ink": "101113",
    "ivory": "f1dfba",
    "coral": "f25525",
    "warm": "c3b9a3",
    "paper": "faefd5",
    "light": "ffc46d",
    "wall": "535050",
    "linen": "ac9e84",
    "teal": "7edacc",
}


def quat(r):
    return Gf.Quatf(Gf.Matrix3d(*r.T.flatten().tolist()).ExtractRotation().GetQuat())


def xyz(x):
    return Gf.Vec3f(*map(float, x))


def transform(node, p, r=None):
    node.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    if r is not None:
        node.AddOrientOp().Set(quat(r))


def look(eye, at, up=(0, 0, 1)):
    z = unit(np.subtract(eye, at))
    x = unit(np.cross(up, z))
    return np.stack((x, np.cross(z, x), z), axis=1)


def pose(node):
    m = np.array(node.ComputeLocalToWorldTransform(0))
    return m[3, :3], m[:3, :3].T


class Stage:
    def __init__(self, layout):
        self.s = s = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(s, 1.0)
        UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(s, "/World")
        sc = P.Scene.Define(s, "/World/Physics")
        sc.CreateGravityDirectionAttr((0, 0, -1))
        sc.CreateGravityMagnitudeAttr(9.81)
        api = PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim())
        api.CreateEnableGPUDynamicsAttr(False)
        api.CreateBroadphaseTypeAttr("MBP")
        api.CreateSolverTypeAttr("TGS")
        self.layout = layout
        self.index = 0
        self.looks = {}
        self.bodies = {}
        self.targets = []
        self.grip = UsdShade.Material.Define(s, "/World/Looks/grip")
        surface = P.MaterialAPI.Apply(self.grip.GetPrim())
        surface.CreateStaticFrictionAttr(layout.friction * 1.2)
        surface.CreateDynamicFrictionAttr(layout.friction)
        surface.CreateRestitutionAttr(0)

    def paint(self, node, color):
        if color is None:
            node.CreateVisibilityAttr("invisible")
            return
        if color not in self.looks:
            path = "/World/Looks/" + color
            mat = UsdShade.Material.Define(self.s, path)
            shader = UsdShade.Shader.Define(self.s, path + "/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            rgb = (np.frombuffer(bytes.fromhex(COLORS[color]), dtype=np.uint8) / 255.0) ** 2.2
            metal = color in ("steel", "brass", "connector_silver", "dynaclaw_aluminum")
            f = Sdf.ValueTypeNames.Float
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(xyz(rgb))
            shader.CreateInput("roughness", f).Set(
                0.26 if metal else 0.36 if color not in ("wood", "wall", "linen") else 0.71
            )
            shader.CreateInput("metallic", f).Set(0.86 if metal else 0.06)
            if color in ("light", "teal"):
                shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(xyz(rgb * 4))
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            self.looks[color] = mat
        UsdShade.MaterialBindingAPI.Apply(node.GetPrim()).Bind(self.looks[color])

    def shape(self, path, pos, size, color, r=None, solid=False):
        self.index += 1
        path += f"/part{self.index}"
        if len(size) == 2:
            radius, half = size
            segments = 80 if radius > 0.01 else 32
            theta = np.arange(segments) * 2 * np.pi / segments
            unit = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(segments)])
            bevel = min(half * 0.32, radius * 0.055, 0.0007)
            rings = [
                (radius - bevel, -half),
                (radius, -half + bevel),
                (radius, half - bevel),
                (radius - bevel, half),
            ]
            points = np.concatenate([unit * rad + [0, 0, z] for rad, z in rings])
            node = UsdGeom.Mesh.Define(self.s, path)
            node.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
            j = np.arange(segments)
            sides = np.stack(
                [j, (j + 1) % segments, (j + 1) % segments + segments, j + segments], -1
            )
            idx = np.concatenate(
                [j[::-1], *(sides.ravel() + k * segments for k in range(3)), j + 3 * segments]
            )
            node.CreateFaceVertexCountsAttr([segments] + [4] * (3 * segments) + [segments])
            node.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(idx.astype(np.int32)))
            node.CreateSubdivisionSchemeAttr("none")
        else:
            node = UsdGeom.Cube.Define(self.s, path)
            node.CreateSizeAttr(2.0)
        transform(node, pos, r)
        if len(size) == 3:
            node.AddScaleOp().Set(xyz(size))
        self.paint(node, color)
        if solid:
            prim = node.GetPrim()
            P.CollisionAPI.Apply(prim)
            if len(size) == 2:
                P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            a = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            a.CreateContactOffsetAttr(0.00028)
            a.CreateRestOffsetAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                self.grip, UsdShade.Tokens.weakerThanDescendants, "physics"
            )
        return node

    def group(self, path, p, r=None):
        n = UsdGeom.Xform.Define(self.s, path)
        transform(n, p, r)
        return n

    def body(self, name, p, r, mass, inertia, center=(0, 0, 0)):
        path = "/World/" + name
        node = self.group(path, p, r)
        self.bodies[name] = node
        prim = node.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        api.CreateDisableGravityAttr(True)
        api.CreateSleepThresholdAttr(0.0)
        api.CreateSolverPositionIterationCountAttr(24)
        api.CreateSolverVelocityIterationCountAttr(4)
        props = P.MassAPI.Apply(prim)
        props.CreateMassAttr(float(mass))
        props.CreateDiagonalInertiaAttr(xyz(inertia))
        props.CreateCenterOfMassAttr(xyz(center))
        return path

    def joint(self, name, parent, p, r, axis, bounds, k, d, value=0.0, rotary=False, servo=False):
        kind = P.RevoluteJoint if rotary else P.PrismaticJoint
        joint = kind.Define(self.s, "/World/Joints/" + name)
        if parent:
            joint.CreateBody0Rel().SetTargets(["/World/" + parent])
        joint.CreateBody1Rel().SetTargets(["/World/" + name])
        joint.CreateLocalPos0Attr(xyz(p))
        joint.CreateLocalRot0Attr(quat(r))
        joint.CreateAxisAttr(axis)
        scale = 180 / np.pi if rotary else 1.0
        joint.CreateLowerLimitAttr(float(bounds[0] * scale))
        joint.CreateUpperLimitAttr(float(bounds[1] * scale))
        if parent:
            state = PhysxSchema.JointStateAPI.Apply(
                joint.GetPrim(), "angular" if rotary else "linear"
            )
            state.CreatePositionAttr(float(value * scale))
        drive = P.DriveAPI.Apply(joint.GetPrim(), "angular" if rotary else "linear")
        drive.CreateTypeAttr("acceleration" if servo else "force")
        drive.CreateStiffnessAttr(float(k / scale))
        drive.CreateDampingAttr(float(d / scale))
        return drive.CreateTargetPositionAttr(float(value * scale))

    def visual(self, taku, path, b, *, collide=False):
        for g in b.findall("geom"):
            if "visual" not in g.get("class", ""):
                continue
            v, f, n = obj(taku.meshes[g.get("mesh")])
            mesh = UsdGeom.Mesh.Define(self.s, path + "/" + g.get("name"))
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
            mesh.CreateFaceVertexCountsAttr(
                Vt.IntArray.FromNumpy(np.full(len(f), 3, dtype=np.int32))
            )
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.reshape(-1)))
            mesh.CreateSubdivisionSchemeAttr("none")
            if n is not None:
                mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n))
                mesh.SetNormalsInterpolation("vertex")
            transform(mesh, vec(g))
            self.paint(mesh, g.get("material") or "photo_white")
            if collide:
                # One hull per shell, not one hull across the open jaws.
                prim = mesh.GetPrim()
                P.CollisionAPI.Apply(prim)
                P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                api.CreateContactOffsetAttr(0.00028)
                api.CreateRestOffsetAttr(0.0)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    self.grip, UsdShade.Tokens.weakerThanDescendants, "physics"
                )

    def robot(self, taku, q, prefix=""):
        for b, p, r in [] if prefix else taku.fixed:
            path = "/World/Base/" + b.get("name")
            self.group(path, p, r)
            self.visual(taku, path, b)
        base, rot = taku.base
        anchor = prefix + "anchor"
        self.body(anchor, base, rot, 10.0, (0.1, 0.1, 0.1))
        fixed = P.FixedJoint.Define(self.s, f"/World/Joints/{prefix}fixed")
        fixed.CreateBody1Rel().SetTargets(["/World/" + anchor])
        fixed.CreateLocalPos0Attr(xyz(base))
        fixed.CreateLocalRot0Attr(quat(rot))
        for i, (p, r) in enumerate(taku.forward(q)):
            b = taku.links[i]
            inert = b.find("inertial")
            name = f"{prefix}link{i}"
            path = self.body(
                name, p, r, inert.get("mass"), vec(inert, "fullinertia")[:3], vec(inert)
            )
            self.visual(taku, path, b, collide=bool(getattr(self.layout, "wing", 0)))
            angular = i < 7
            offset = taku.offsets[i]
            parent = f"{prefix}link{min(i - 1, 6)}" if i else anchor
            axis = "XYZ"[np.argmax(taku.axes[i])]
            if angular:
                k, d, x = 42000, 380, q[i]
            else:
                sign = 2 * i - 15
                k, d, x = 530.0, 12.0, sign * OPEN
                center = TIP - offset
                self.shape(
                    path,
                    center + [0, sign * 0.002, 0.012],
                    (0.006, 0.00155, 0.012),
                    None,
                    solid=True,
                )
                self.shape(
                    path, center + [0, sign * 0.009, 0.032], (0.007, 0.005, 0.015), None, solid=True
                )
            attr = self.joint(
                name,
                parent,
                offset,
                np.eye(3),
                axis,
                taku.limits[i],
                k,
                d,
                x,
                angular,
                angular,
            )
            self.targets.append(attr)
        root = fixed.GetPrim()
        P.ArticulationRootAPI.Apply(root)
        art = PhysxSchema.PhysxArticulationAPI.Apply(root)
        art.CreateEnabledSelfCollisionsAttr(False)
        art.CreateSolverPositionIterationCountAttr(32)
        art.CreateSolverVelocityIterationCountAttr(4)

    def lights(self):
        sky = UsdLux.DomeLight.Define(self.s, "/World/Sky")
        from pathlib import Path

        sky.CreateTextureFileAttr(str(Path("assets/studio/studio_small_09_2k.hdr").resolve()))
        sky.CreateTextureFormatAttr("latlong")
        sky.CreateIntensityAttr(600)
        sky.CreateColorAttr((0.76, 0.82, 1.0))
        for name, eye, at, w, h, power, color in [
            (
                "Window",
                (0.96, 0.32, 1.96),
                (0.16, -0.20, 0.78),
                1.25,
                1.05,
                1000,
                (1.0, 0.86, 0.70),
            ),
            (
                "Bounce",
                (0.63, -1.12, 1.47),
                (0.18, -0.10, 0.88),
                0.98,
                0.81,
                650,
                (0.74, 0.86, 1.0),
            ),
            ("Rim", (-0.57, -0.28, 1.80), (0.12, -0.2, 1.08), 1.43, 0.35, 1500, (1.0, 0.70, 0.40)),
        ]:
            light = UsdLux.RectLight.Define(self.s, "/World/" + name)
            transform(light, eye, look(eye, at))
            light.CreateWidthAttr(w)
            light.CreateHeightAttr(h)
            light.CreateIntensityAttr(power * 4)
            light.CreateColorAttr(xyz(color))
