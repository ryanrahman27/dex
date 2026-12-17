"""Author an unmarked instrument dial and opposed jaws in metres using USD Physics."""

import math
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

DARK = (0.045, 0.049, 0.052)
ALLOY = (0.44, 0.47, 0.49)
BLACK = (0.013, 0.014, 0.016)


def paint(geom, color, metal=0.0, rough=0.4):
    geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    stage = geom.GetPrim().GetStage()
    uid = "mat_" + "_".join(str(round(i * 1000)) for i in (*color, metal, rough))
    path = "/Rig/Looks/" + uid
    mat = UsdShade.Material.Get(stage, path)
    if not mat:
        from pxr import Sdf

        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        for name, value in (("metallic", metal), ("roughness", rough)):
            shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)


def make(path, hand, r=0.022, style=0, mu=1.2, detail=True):
    stage = Usd.Stage.CreateNew(str(Path(path).resolve()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    rig = UsdGeom.Xform.Define(stage, "/Rig").GetPrim()
    stage.SetDefaultPrim(rig)
    UsdPhysics.ArticulationRootAPI.Apply(rig)
    material = UsdShade.Material.Define(stage, "/Rig/Rubber")
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateDynamicFrictionAttr(mu)
    mat.CreateStaticFrictionAttr(mu)
    mat.CreateRestitutionAttr(0.0)

    def shape(parent, name, pos, dims, color, rot=0, contact=False, metal=0.0):
        path = parent.GetPath().AppendChild(name)
        if len(dims) == 1:
            g = UsdGeom.Sphere.Define(stage, path)
            g.CreateRadiusAttr(dims[0])
        elif len(dims) == 2:
            g = UsdGeom.Cylinder.Define(stage, path)
            g.CreateRadiusAttr(dims[0])
            g.CreateHeightAttr(dims[1])
        else:
            g = UsdGeom.Cube.Define(stage, path)
            g.CreateSizeAttr(1.0)
        g.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if rot:
            g.AddRotateZOp().Set(math.degrees(rot))
        if len(dims) == 3:
            g.AddScaleOp().Set(Gf.Vec3f(*dims))
        if color is not None:
            paint(g, color, metal)
        else:
            g.MakeInvisible()
        if contact:
            from pxr import Sdf

            UsdPhysics.CollisionAPI.Apply(g.GetPrim())
            g.GetPrim().CreateAttribute("mjc:solref", Sdf.ValueTypeNames.Float2).Set(
                Gf.Vec2f(0.009, 1.0)
            )
            g.GetPrim().CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.FloatArray).Set(
                [0.9998, 0.9999, 0.001, 0.5, 2.0]
            )
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material, materialPurpose="physics")
        return g

    def body(name, pos, mass, inertia):
        link = UsdGeom.Xform.Define(stage, "/Rig/" + name)
        link.AddTranslateOp().Set(Gf.Vec3d(*pos))
        prim = link.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(mass)
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0))
        mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1))
        return prim

    def joint(name, b0, b1, kind, origin=(0, 0, 0)):
        j = kind.Define(stage, "/Rig/" + name)
        if b0:
            j.CreateBody0Rel().SetTargets([b0.GetPath()])
        j.CreateBody1Rel().SetTargets([b1.GetPath()])
        j.CreateLocalPos0Attr(Gf.Vec3f(*origin))
        j.CreateLocalPos1Attr(Gf.Vec3f(0))
        if kind == UsdPhysics.PrismaticJoint:
            j.CreateAxisAttr("Y")
            j.CreateLowerLimitAttr(-0.025)
            j.CreateUpperLimitAttr(0.025)
        if kind == UsdPhysics.RevoluteJoint:
            j.CreateAxisAttr("Z")
            j.CreateLowerLimitAttr(-175.0)
            j.CreateUpperLimitAttr(175.0)
        return j

    base = body("base", (0, 0, 0), 0.25, (0.002,) * 3)
    joint("fixed", None, base, UsdPhysics.FixedJoint)
    if hand:
        palm = body("wrist", (0, 0, 0.04), 0.2, (0.0004, 0.0004, 0.0005))
        joint("yaw", base, palm, UsdPhysics.RevoluteJoint, (0, 0, 0.04))
        for side, sign in (("left", 1), ("right", -1)):
            finger = body(side, (0, sign * 0.04, 0.04), 0.046, (0.00001,) * 3)
            joint(side + "_slide", palm, finger, UsdPhysics.PrismaticJoint, (0, sign * 0.04, 0))
            shape(finger, "pad", (0, 0, 0), (0.017, 0.012, 0.021), BLACK, contact=True)
            shape(finger, "jaw", (0, sign * 0.011, 0.009), (0.020, 0.012, 0.041), ALLOY, metal=0.76)
            if detail:
                for k in range(3):
                    shape(
                        finger,
                        f"rib{k}",
                        (0, sign * (0.0068 + k * 0.0035), 0.0296),
                        (0.016, 0.001, 0.0005),
                        DARK,
                    )
        stage.GetRootLayer().Save()
        return
    cap = body("rotor", (0, 0, 0.04), 0.095, (0.00004, 0.00004, 0.000065))
    joint("dial", base, cap, UsdPhysics.RevoluteJoint, (0, 0, 0.04))
    # Spherical equator approximates a crowned knob at the pad contact plane.
    shape(cap, "collision", (0, 0, 0), (r,), None, contact=True)
    panel, face, handle = [
        ((0.16, 0.18, 0.19), DARK, ALLOY),
        ((0.32, 0.29, 0.23), (0.05, 0.04, 0.03), (0.76, 0.65, 0.42)),
        ((0.04, 0.055, 0.063), (0.48, 0.52, 0.52), BLACK),
        ((0.27, 0.28, 0.29), BLACK, (0.51, 0.54, 0.55)),
        ((0.067, 0.051, 0.038), (0.33, 0.265, 0.17), (0.035, 0.028, 0.023)),
        ((0.33,) * 3, (0.115,) * 3, (0.28,) * 3),
    ][style]
    shape(base, "plate", (0, 0, 0.007), (0.19, 0.16, 0.012), panel, metal=0.45)
    shape(base, "rim", (0, 0, 0.014), (0.043, 0.002), ALLOY, metal=0.8)
    shape(base, "bezel", (0, 0, 0.016), (0.041, 0.003), BLACK)
    shape(cap, "skirt", (0, 0, -0.017), (r + 0.003, 0.007), face, metal=0.45)
    shape(cap, "barrel", (0, 0, 0), (r, 0.031), face, metal=0.24)
    shape(cap, "lip", (0, 0, 0.015), (r * 0.99, 0.002), ALLOY, metal=0.76)
    shape(cap, "top", (0, 0, 0.016), (r * 0.9, 0.001), face)
    # Functional asymmetric selector lever. Its long end indicates the setting.
    if style == 5:
        # Held-out cast selector with a tapered paddle, recessed screw and vented housing.
        for j in range(9):
            shape(
                cap,
                f"paddle{j}",
                (r * (j + 0.15) / 10, 0, 0.019),
                (r * 0.108, r * (0.54 - 0.036 * j), 0.005),
                handle,
            )
        shape(cap, "boss", (0, 0, 0.018), (r * 0.31, 0.006), handle)
        shape(cap, "screw", (0, 0, 0.0215), (r * 0.14, 0.001), ALLOY, metal=0.92)
        for j in range(11):
            shape(base, f"vent{j}", (0.054, (j - 5) * 0.004, 0.013), (0.016, 0.002, 0.0004), BLACK)
    else:
        shape(
            cap,
            "selector",
            (r * 0.32, 0, 0.019),
            (r * 1.34, r * (0.31 + 0.045 * style), 0.005),
            handle,
            metal=0.35,
        )
    if style in (1, 3, 4):
        shape(cap, "boss", (0, 0, 0.018), (r * 0.39, 0.006), handle, metal=0.4)
    if detail:
        for k in range(41):
            a = (k - 20) * math.pi / 24
            size = 0.006 if k % 5 == 0 else 0.0025
            shape(
                base,
                f"tick{k}",
                ((0.039 - size / 2) * math.cos(a), (0.039 - size / 2) * math.sin(a), 0.0176),
                (size, 0.00058, 0.00025),
                (0.73, 0.73, 0.68),
                a,
            )
        for k in range(4):
            x, y = 0.061 * (-1 if k < 2 else 1), 0.054 * (-1 if k % 2 else 1)
            shape(base, f"bolt{k}", (x, y, 0.014), (0.003, 0.002), ALLOY, metal=0.84)
            shape(base, f"slot{k}", (x, y, 0.0151), (0.004, 0.00055, 0.00025), BLACK, 0.45 * k)
        for k in range(48):
            a = k * math.pi / 24
            shape(
                cap,
                f"flute{k}",
                (r * 0.99 * math.cos(a), r * 0.99 * math.sin(a), 0),
                (0.0009, 0.0015, 0.026),
                face,
                a,
                metal=0.48,
            )
    stage.GetRootLayer().Save()
