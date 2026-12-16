"""Render a short, labeled film from actual policy trajectories at simulation speed."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from taku_live.adaptive import AdaptiveNet
from taku_live.pick_trials import laboratory, trial

W, H = 1280, 720
IVORY = (251, 247, 233)
ACCENT = (255, 156, 71)
# Development seeds, independent of the final benchmark.
SHOTS = [
    ("mixed", 32000, "normal", "ACQUIRE"),
    ("round", 32001, "palette", "TRANSFER"),
    ("blocks", 32003, "restart", "RESUME"),
    ("mixed", 32001, "late", "REACQUIRE"),
]


@lru_cache
def font(size, mono=False):
    for path in (
        ("C:/Windows/Fonts/consola.ttf", "DejaVuSansMono.ttf")
        if mono
        else ("C:/Windows/Fonts/seguisb.ttf", "DejaVuSans-Bold.ttf")
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def studio(model):
    # Only render materials change. Geometry and all joint and object paths stay recorded.
    model.geom("worktop").rgba[:3] = [0.185, 0.171, 0.154]
    model.geom("floor").rgba[:3] = [0.092, 0.085, 0.076]
    for i in range(2):
        for j in range(2):
            model.geom(f"post_{i}_{j}").rgba[:3] = [0.26, 0.23, 0.2]
    for name in ("left", "right"):
        for suffix in ("", "_x-1", "_x1", "_y-1", "_y1"):
            model.geom(name + suffix).rgba[:3] = (
                [0.28, 0.255, 0.215] if suffix else [0.225, 0.21, 0.185]
            )
    model.vis.headlight.ambient[:] = [0.33, 0.31, 0.29]
    model.vis.headlight.diffuse[:] = [0.35, 0.34, 0.32]
    model.light_diffuse[:] = [0.78, 0.71, 0.62]
    model.light_castshadow[:] = True


def camera(model, eye, center, fov):
    cam = model.camera("table")
    cam.pos[:] = eye
    z = np.subtract(eye, center)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    mj.mju_mat2Quat(cam.quat, np.stack([x, np.cross(z, x), z], 1).ravel())
    cam.fovy[0] = fov


def view(model, idx, progress, target):
    focus = np.r_[target[:2], 0.727]
    if idx == 0 and progress < 0.40:
        return camera(
            model, [1.12 - 0.35 * progress, -1.13 + 0.23 * progress, 1.43], [0.075, -0.09, 1.02], 45
        )
    if idx == 1:
        return camera(model, [0.72, 0.04 - 0.13 * progress, 0.86], [0.205, -0.19, 0.706], 31)
    if idx == 2:
        return camera(
            model,
            [0.49, -0.72 + 0.09 * progress, 0.94],
            focus * 0.55 + np.array([0.218, -0.19, 0.735]) * 0.45,
            32,
        )
    return camera(
        model,
        [0.76 - 0.09 * progress, -0.32 + 0.12 * progress, 0.956],
        focus * 0.55 + np.array([0.212, -0.19, 0.71]) * 0.45,
        30,
    )


def title(rgb, index, t, n, row, sensor):
    frame = Image.fromarray(rgb)
    overlay = Image.new("RGBA", frame.size)
    draw = ImageDraw.Draw(overlay)
    for y in range(176):
        draw.line((0, H - y, W, H - y), fill=(9, 10, 12, int(168 * (1 - y / 176) ** 1.8)))
    draw.rounded_rectangle((46, 36, 250, 72), radius=7, fill=(12, 12, 12, 188))
    draw.ellipse((60, 49, 70, 59), fill=ACCENT)
    draw.text((82, 43), "TAKU   /   LAB 01", font=font(19, True), fill=IVORY)
    if index == 0 and t / n < 0.40:
        draw.text((46, 244), "Taku Live", font=font(75), fill=IVORY)
        draw.text((51, 350), "01    /    ADAPTIVE PICKING", font=font(21, True), fill=ACCENT)
    if index == 2 and sensor is not None:
        inset = Image.fromarray(sensor[1]).resize((196, 196), Image.Resampling.BILINEAR)
        draw.rounded_rectangle((1030, 37, 1236, 273), radius=8, fill=(12, 12, 12, 212))
        overlay.paste(inset, (1035, 42))
        draw.text((1045, 245), "WRIST  /  RGB", font=font(17, True), fill=IVORY)
    draw.text((48, H - 113), SHOTS[index][3], font=font(38), fill=IVORY)
    caption = (
        "DUAL RGB   /   JOINT CONTROL",
        "UNSEEN COLOR   /   CYLINDER",
        "POLICY RESTART   /   DESCENT",
        "LATERAL PUSH   /   DESCENT",
    )[index]
    draw.text((50, H - 58), caption, font=font(17, True), fill=IVORY)
    draw.text(
        (W - 50, H - 87), f"0{index + 1}   /   04", font=font(22, True), fill=IVORY, anchor="ra"
    )
    draw.text((W - 50, H - 56), "MUJOCO   SIM    1x", font=font(17, True), fill=IVORY, anchor="ra")
    event = row["event_frame"]
    if event is not None and event <= t < event + 20:
        draw.rounded_rectangle((W - 245, 36, W - 46, 72), radius=7, fill=(22, 19, 16, 215))
        draw.text(
            (W - 62, 43),
            "MEMORY RESET" if index == 2 else "PUSH   0.65 m/s",
            fill=ACCENT,
            anchor="ra",
            font=font(18, True),
        )
    if t >= n - 7:
        draw.text((W - 50, H - 120), "LIFT VERIFIED", font=font(18, True), fill=ACCENT, anchor="ra")
    draw.rectangle((0, H - 4, int(W * (index + (t + 1) / n) / len(SHOTS)), H), fill=ACCENT)
    return np.asarray(Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB"))


def run(out, preview):
    out.mkdir(exist_ok=True, parents=True)
    net = AdaptiveNet()
    writer = None
    if not preview:
        writer = imageio_ffmpeg.write_frames(
            str(out / "adaptive-pick.mp4"),
            (W, H),
            fps=25,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
    results = []
    try:
        for i, (profile, seed, case, _) in enumerate(SHOTS):
            trace = []
            with laboratory(profile) as lab:
                row = trial(lab, net, seed, case, record=trace)
                w = lab[0].w
            print(row, flush=True)
            if not row["success"]:
                raise RuntimeError(
                    "A recorded attempt failed. Review its outcome before exporting."
                )
            results.append(row)
            studio(w.m)
            d = mj.MjData(w.m)
            with mj.Renderer(w.m, height=H, width=W) as renderer:
                for t, (q, sensor, time) in enumerate(trace):
                    if preview and t not in (3, len(trace) // 2):
                        continue
                    d.qpos[:] = q
                    d.time = time
                    mj.mj_forward(w.m, d)
                    target = d.body(row["target"]).xpos.copy()
                    view(w.m, i, t / len(trace), target)
                    mj.mj_camlight(w.m, d)
                    renderer.update_scene(d, camera="table")
                    frame = title(renderer.render(), i, t, len(trace), row, sensor)
                    if preview:
                        Image.fromarray(frame).resize((640, 360)).save(
                            out / f"shot-{i}-{t}.jpg", quality=94
                        )
                    else:
                        writer.send(np.ascontiguousarray(frame))
    finally:
        if writer:
            writer.close()
    (out / "reel.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/reel"))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    run(args.out, args.preview)
