"""Two real-time, continuous pick and place rollouts, re-lit after execution."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from pick_reel import ACCENT, IVORY, H, W, camera, font, studio
from PIL import Image, ImageDraw

from taku_live.adaptive import AdaptiveNet
from taku_live.transfer import TransferNet
from taku_live.transfer_trials import laboratory, trial

SHOTS = [("faceted", 37000, "combined"), ("mixed", 35001, "occupied")]


def frame_text(image, index, row, t, phase, first_place, length, elapsed):
    frame = Image.fromarray(image).convert("RGBA")
    layer = Image.new("RGBA", frame.size)
    d = ImageDraw.Draw(layer)
    for j in range(196):
        d.line((0, H - 1 - j, W, H - 1 - j), fill=(9, 11, 13, int(194 * (1 - j / 196) ** 1.65)))
    d.rounded_rectangle((44, 36, 273, 73), radius=8, fill=(14, 14, 13, 193))
    d.ellipse((59, 50, 68, 59), fill=ACCENT)
    d.text((79, 43), "TAKU   /   LAB 02", font=font(19, True), fill=IVORY)
    d.rounded_rectangle((1030, 36, 1236, 73), radius=8, fill=(14, 14, 13, 193))
    d.text((1047, 43), f"{index + 1:02}   /   {elapsed:05.2f} S", font=font(19, True), fill=IVORY)
    step = row["steps"][0]
    if index == 0 and phase == "pick":
        if t < step["push"]:
            title, sub = "Moving targets", "01    /    DUAL RGB     +     JOINT ENCODERS"
        else:
            title, sub = "Reacquire", "LATERAL PUSH     /     0.78 M/S"
    elif index == 0:
        title, sub = "Follow the tray", "VISUAL TRACKING     /     54 MM SLIDE"
    elif phase == "pick":
        title, sub = "A second delivery", "02    /    MIXED GEOMETRY"
    else:
        title, sub = "Find the open slot", "ONE SLOT OCCUPIED     /     VISUAL PLACEMENT"
    d.text((46, H - 132), title, font=font(49), fill=IVORY)
    d.text((49, H - 59), sub, font=font(18, True), fill=ACCENT)
    d.text((W - 45, H - 59), "MUJOCO   /   25 HZ", font=font(18, True), fill=IVORY, anchor="ra")
    d.rectangle((0, H - 5, round(W * (t + 1) / length), H), fill=ACCENT)
    cut = round(W * first_place / length)
    d.rectangle((cut - 2, H - 10, cut + 2, H), fill=IVORY)
    return np.asarray(Image.alpha_composite(frame, layer).convert("RGB"))


def render(out, preview):
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    writer = None
    if not preview:
        writer = imageio_ffmpeg.write_frames(
            str(out / "reactive-transfer.mp4"),
            (W, H),
            fps=25,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
    try:
        for i, (profile, seed, case) in enumerate(SHOTS):
            trace = []
            with laboratory(profile) as lab:
                row = trial(lab, AdaptiveNet(), TransferNet(), seed, case, record=trace)
                m = lab[0].w.m
            reports.append(row)
            print(row, flush=True)
            if not row["success"]:
                raise RuntimeError("Physical grade failed. Review the rollout before publishing.")
            step = row["steps"][0]
            # At handoff the final hold and the next observation can share a time.
            trace = list({round(r[2], 6): r for r in trace}.values())
            if not np.allclose(np.diff([r[2] for r in trace]), 0.04):
                raise ValueError("Nonuniform sample timing")
            first = next(t for t, r in enumerate(trace) if r[3] == "place")
            studio(m)
            for name, tint in (
                ("left", np.array([0.09, 0.45, 0.52])),
                ("right", np.array([0.85, 0.39, 0.09])),
            ):
                for suffix in ("", "_x-1", "_x1", "_y-1", "_y1"):
                    m.geom(name + suffix).rgba[:3] = tint * (0.94 if suffix else 0.64)
            data = mj.MjData(m)
            with mj.Renderer(m, height=H, width=W) as renderer:
                for t, (q, mocap, time, phase, _) in enumerate(trace):
                    if preview and t not in (
                        8,
                        step.get("push", first // 2) + 6,
                        first + 8,
                        first + 45,
                        len(trace) - 5,
                    ):
                        continue
                    data.qpos[:] = q
                    data.mocap_pos[:] = mocap
                    data.time = time
                    mj.mj_forward(m, data)
                    obj = data.body(step["target"]).xpos
                    dest = data.geom(step["tray"]).xpos
                    if phase == "pick":
                        u = t / first
                        focus = (
                            np.array([0.214, -0.19, 0.731]) * 0.55 + np.r_[obj[:2], 0.716] * 0.45
                        )
                        eye = (
                            [0.65 - 0.08 * u, -0.48 + 0.16 * u, 0.966]
                            if i == 0
                            else [0.652, 0.082 - 0.11 * u, 0.918]
                        )
                        camera(m, eye, focus, 32)
                    else:
                        u = (t - first) / (len(trace) - first)
                        focus = (
                            np.array([0.252, -0.19, 0.709]) * 0.38
                            + np.array([0.333, dest[1], 0.695]) * 0.62
                        )
                        eye = (
                            [0.66 - 0.055 * u, 0.21 - 0.09 * u, 0.982]
                            if i == 0
                            else [0.69 - 0.065 * u, -0.03 - 0.105 * u, 1.127]
                        )
                        camera(m, eye, focus, 32)
                    mj.mj_camlight(m, data)
                    renderer.update_scene(data, camera="table")
                    frame = frame_text(
                        renderer.render(), i, row, t, phase, first, len(trace), time - trace[0][2]
                    )
                    if preview:
                        Image.fromarray(frame).resize((640, 360)).save(
                            out / f"take-{i}-{t:03}.jpg", quality=94
                        )
                    else:
                        writer.send(np.ascontiguousarray(frame))
    finally:
        if writer:
            writer.close()
    (out / "transfer-reel.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/transfer-reel"))
    args = p.parse_args()
    render(args.out, args.preview)
