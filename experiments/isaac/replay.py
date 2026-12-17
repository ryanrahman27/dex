"""Export an animated Isaac timeline with the measured stereo booth performance."""

import numpy as np


def export(stage, frames, root, lens, tracks=None):
    from music import mix
    from pxr import Gf, OmniAudioSchema, Sdf, Usd, UsdGeom, UsdPhysics
    from stage import quat

    root.mkdir(parents=True, exist_ok=True)
    wave = root / "mix.wav"
    mix(wave, frames + frames[-1:] * 150, 30, tracks)
    end = len(frames) + 150
    s = stage.s
    s.SetTimeCodesPerSecond(30)
    s.SetFramesPerSecond(30)
    s.SetStartTimeCode(0)
    s.SetEndTimeCode(end)
    # This is a replay. Do not integrate the already recorded physics a second time.
    s.RemovePrim("/World/Joints")
    s.RemovePrim("/World/Physics")
    for prim in s.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    ops = {k: UsdGeom.Xformable(node).GetOrderedXformOps() for k, node in stage.bodies.items()}
    for i, frame in enumerate(frames):
        for k, (p, r) in frame["poses"].items():
            ops[k][0].Set(Gf.Vec3d(*p), i)
            ops[k][1].Set(quat(np.asarray(r)), i)
    for op, rpm in zip(stage.platters, [33.333, 45.0]):
        op.Set(0.0, 0)
        op.Set(-rpm * 6 * end / 30, end)
    camera = UsdGeom.Camera.Define(s, "/World/BoothCam")
    camera.AddTranslateOp().Set(Gf.Vec3d(*lens.origin))
    camera.AddOrientOp().Set(quat(lens.rotation))
    camera.CreateVerticalApertureAttr(20.0)
    camera.CreateHorizontalApertureAttr(20.0 * 16 / 9)
    camera.CreateFocalLengthAttr(10.0 / lens.tangent)
    dest = str((root / "booth.usdc").resolve())
    if not s.GetRootLayer().Export(dest):
        raise RuntimeError("USD export failed")
    replay = Usd.Stage.Open(dest)
    sound = OmniAudioSchema.OmniSound.Define(replay, "/World/Mix")
    sound.CreateFilePathAttr(Sdf.AssetPath("./mix.wav"))
    sound.CreateAuralModeAttr("nonSpatial")
    sound.CreateStartTimeAttr().Set(Sdf.TimeCode(0))
    sound.CreateEndTimeAttr().Set(Sdf.TimeCode(end))
    replay.GetRootLayer().Save()
    del replay, sound
    check = Usd.Stage.Open(dest)
    audio = OmniAudioSchema.OmniSound.Get(check, "/World/Mix")
    if (
        not audio.GetFilePathAttr().Get().resolvedPath
        or audio.GetAuralModeAttr().Get() != "nonSpatial"
    ):
        raise ValueError("Unresolved audio")
    if check.GetPrimAtPath("/World/link6").GetAttribute(
        "xformOp:translate"
    ).GetNumTimeSamples() != len(frames):
        raise ValueError("Incomplete arm motion")
    print("REPLAY", dest, end, "samples", audio.GetFilePathAttr().Get().resolvedPath)
