"""Recording studio set dressing. The table is clear around the interaction area."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from taku import turn

ASSETS = Path("assets/studio")


def wood(stage):
    path = "/World/Studio/Top"
    node = UsdGeom.Mesh.Define(stage.s, path)
    node.CreatePointsAttr(
        [(0.105, -1.01, 0.65), (0.73, -1.01, 0.65), (0.73, 0.72, 0.65), (0.105, 0.72, 0.65)]
    )
    node.CreateFaceVertexCountsAttr([4])
    node.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    node.CreateSubdivisionSchemeAttr("none")
    uv = UsdGeom.PrimvarsAPI(node).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    uv.Set([(0.12, 0), (0.61, 0), (0.61, 1.37), (0.12, 1.37)])
    printed(stage, node, ASSETS / "wood_table_001_diff_2k.jpg", "Walnut", (0.55, 0.42, 0.32, 1))


def printed(stage, node, file, name, scale):
    root = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage.s, root)
    surf = UsdShade.Shader.Define(stage.s, root + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.43)
    tex = UsdShade.Shader.Define(stage.s, root + "/Grain")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(file.resolve()))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
    for k in "ST":
        tex.CreateInput("wrap" + k, Sdf.ValueTypeNames.Token).Set("repeat")
    reader = UsdShade.Shader.Define(stage.s, root + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(node.GetPrim()).Bind(mat)


def cable(stage, points, diameter=0.006):
    stage.index += 1
    curve = UsdGeom.BasisCurves.Define(stage.s, f"/World/Studio/Lead{stage.index}")
    curve.CreateTypeAttr("cubic")
    curve.CreateBasisAttr("catmullRom")
    curve.CreateCurveVertexCountsAttr([len(points)])
    curve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(points, dtype=np.float32)))
    curve.CreateWidthsAttr([diameter])
    curve.SetWidthsInterpolation("constant")
    stage.paint(curve, "ink")


def studio(stage, booth=False, performance=False):
    def add(p, s, c, r=None):
        return stage.shape("/World/Studio", p, s, c, r)

    add((0.4175, -0.145, 0.625), (0.3125, 0.865, 0.0249), "wood")
    wood(stage)
    if not performance:
        legends(stage)
    add((0.4175, -0.145, 0.598), (0.301, 0.846, 0.004), "charcoal")
    for side in (-0.94, 0.62):
        for x in (0.15, 0.68):
            add((x, side, 0.30), (0.027, 0.027, 0.30), "graphite")
    add((0.28, -0.20, 0.652), (0.175, 0.213, 0.002), "charcoal")
    add((0.28, -0.20, 0.654), (0.172, 0.21, 0.0004), "slate")
    add((0, 0, -0.023), (4, 4, 0.022), "wall")
    add((-1.37, 0, 1.55), (0.04, 3, 1.56), "ink")
    add((0, 1.31, 1.55), (3, 0.04, 1.56), "wall")
    add((0, -1.73, 1.55), (3, 0.04, 1.56), "slate")
    for i in range(55):
        y = -1.65 + i * 0.055
        add((-1.31, y, 1.52), (0.018, 0.018, 1.52), "wood" if i // 8 % 2 else "wall")
    for i in range(7):
        add((-1.281, -1.45 + i * 0.43, 1.6), (0.004, 0.003, 0.56), "light")
    for i in range(5):
        x = -1.12 + i * 0.53
        add((x, 1.21, 1.43), (0.24, 0.034, 0.61), "charcoal")
        for j in range(14):
            add((x - 0.224 + j * 0.034, 1.17, 1.43), (0.013, 0.023, 0.61), "graphite")
    for z in (0.51, 1.05, 2.07):
        add((0, 1.045, z), (1.32, 0.153, 0.021), "wood")
        add((0, 1.03, z - 0.023), (1.30, 0.006, 0.003), "light")
    for i in range(53):
        x = -0.84 + i * 0.016
        add((x, 1.07, 0.692), (0.006, 0.143, 0.16), ["navy", "wall", "linen", "ink", "wood"][i % 5])
    # Near-field monitors, rubber isolators, twin cones, trim rings and screws.
    for y in (-0.863, 0.463) if booth else (-0.77, 0.46):
        r = turn((0, 1, 0), -np.pi / 2)
        add((0.512, y, 0.66), (0.093, 0.105, 0.01), "ink")
        add((0.512, y, 0.84), (0.113, 0.108, 0.17), "graphite")
        add((0.397, y, 0.84), (0.004, 0.101, 0.164), "charcoal")
        for z, rad in ((0.785, 0.084), (0.939, 0.046)):
            for i, (scale, finish) in enumerate(
                [(1, "ink"), (0.95, "wall"), (0.88, "ink"), (0.78, "graphite"), (0.36, "charcoal")]
            ):
                add((0.391 - i * 0.0016, y, z), (rad * scale, 0.0012), finish, r)
            for k in range(6):
                a = k * np.pi / 3
                add(
                    (0.389, y + rad * 0.96 * np.cos(a), z + rad * 0.96 * np.sin(a)),
                    (0.002, 0.001),
                    "steel",
                    r,
                )
        add((0.39, y, 0.70), (0.002, 0.008, 0.0015), "teal")
    if performance:
        return
    if booth:
        from decks import decks

        decks(stage)
        return
    # A second, stationary rack beside the task, with line jacks and a meter.
    add((0.32, 0.19, 0.687), (0.113, 0.095, 0.037), "navy")
    add((0.32, 0.19, 0.725), (0.109, 0.092, 0.001), "graphite")
    for k in range(6):
        y = 0.12 + k * 0.026
        add((0.245, y, 0.727), (0.01, 0.002), "steel")
        add((0.245, y, 0.729), (0.007, 0.001), "ink")
        for x in (0.287, 0.33):
            add((x, y, 0.737), (0.011, 0.011), "ink")
            add((x, y, 0.749), (0.009, 0.001), "steel")
        for i in range(10):
            add((0.36 + 0.005 * i, y, 0.727), (0.0015, 0.004, 0.0008), "teal" if i <= k else "ink")
    for i in range(3):
        x = 0.205 + i * 0.027
        cable(
            stage,
            [
                (x, -0.065, 0.69),
                (x, -0.045, 0.69),
                (x, 0.004, 0.69),
                (x, 0.032, 0.66),
                (x + 0.06, 0.066, 0.664),
                (x + 0.202, 0.059, 0.663),
                (x + 0.31, 0.011, 0.653),
                (x + 0.36, 0.13, 0.654),
                (x + 0.31, 0.32, 0.656),
                (x + 0.23, 0.39, 0.67),
            ],
        )


def legends(stage):
    """Screen-printed faceplates. Keep the moving surfaces and depth profiles clear."""
    from PIL import Image, ImageDraw, ImageFont

    font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    if not font.exists():
        return
    labels = [
        ("patch", "01    PATCH"),
        ("level", "02    LEVEL"),
        ("dial", "03    TUNE"),
        ("key", "04    REC"),
    ]
    for name, legend in labels:
        rgb = Image.new("RGB", (768, 128), (37, 37, 39))
        draw = ImageDraw.Draw(rgb)
        draw.text(
            (384, 63),
            legend,
            font=ImageFont.truetype(str(font), 71),
            anchor="mm",
            fill=(230, 222, 199),
        )
        dest = ASSETS / (name + ".png")
        rgb.save(dest)
        x, y = stage.layout.centers[name]
        y += 0.061 if name == "key" else -0.061
        z = 0.01122 if name != "key" else 0.0093
        w = 0.027
        h = 0.0045
        node = UsdGeom.Mesh.Define(stage.s, "/World/Panel/print_" + name)
        node.CreatePointsAttr(
            [(x - w, y - h, z), (x + w, y - h, z), (x + w, y + h, z), (x - w, y + h, z)]
        )
        node.CreateFaceVertexCountsAttr([4])
        node.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        node.CreateSubdivisionSchemeAttr("none")
        uv = UsdGeom.PrimvarsAPI(node).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        )
        uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        printed(stage, node, dest, "label_" + name, (1, 1, 1, 1))
