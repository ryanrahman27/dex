"""Render the actual arm trajectory from two independent observer cameras."""

import math
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .arm_scene import CENTER
from .hanoi_media import font
from .workshop_media import view


def detail(t):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    face = getattr(t, "face", None)
    height = face.top[2] - 0.01 if face is not None else 0.705
    cam.lookat[:] = [*(t.xy if t.xy is not None else CENTER), height]
    cam.distance = 0.251
    cam.elevation = -22
    cam.azimuth = 164
    return cam


def measure(t):
    xyz, yaw, gap = t.b.sensors()
    return {
        "phase": t.stage,
        "step": t.motor.t,
        "time": round(float(t.b.d.time), 3),
        "angle": round(math.degrees(t.b.d.joint("dial").qpos[0]), 2),
        "estimate": round(math.degrees(t.estimate), 2)
        if t.estimate is not None and t.stage == "turn"
        else None,
        "grip": round(2000 * float(gap), 1),
        "yaw": round(math.degrees(yaw), 2),
        "height": round((float(xyz[2]) - 0.65) * 1000, 1),
        "pads": t.b.contacts(),
        "cycle": t.cycle,
        "goal": round(math.degrees(t.goal), 2),
        "target": None if t.xy is None else np.round(t.xy * 1000, 1).tolist(),
        "loaded_ms": t.bilateral,
    }


class Film:
    """Synchronized split views of measured motion with feedback images and telemetry."""

    def __init__(self, output):
        self.path = Path(output)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        from shutil import which

        ffmpeg = which("ffmpeg")
        if not ffmpeg:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        self.proc = subprocess.Popen(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1440x900",
                "-framerate",
                "24",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.path),
            ],
            stdin=subprocess.PIPE,
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("ffmpeg export failed")

    def clip(self, b, t, number):
        use = [None]
        best = 0
        history = []
        with mj.Renderer(b.m, 594, 820) as hero, mj.Renderer(b.m, 396, 540) as close:

            def tick(trial):
                nonlocal best
                row = measure(trial)
                history.append(row)
                w, h = 1440, 900
                cream = "#f3f2ea"
                dim = "#98aaac"
                mint = "#9ae2c6"
                gold = "#ffc579"
                canvas = Image.new("RGB", (w, h), "#0e1618")
                pen = ImageDraw.Draw(canvas)

                def text(x, y, value, size=20, color=cream, anchor="lm"):
                    pen.text((x, y), value, font=font(size), fill=color, anchor=anchor)

                text(40, 45, "TAKU    /    ARM LAB", 27, mint)
                text(
                    454,
                    45,
                    f"0{number}     {b.design.upper()}     /     SEED {t.row['seed']}",
                    18,
                    dim,
                )
                text(1400, 45, "MUJOCO 4     •     7 DOF     •     0.8×", 17, dim, "rm")
                canvas.paste(Image.fromarray(view(b, hero, "cell")), (40, 90))
                canvas.paste(Image.fromarray(view(b, close, detail(t))), (876, 90))
                if trial.camera == "survey":
                    use[0] = trial.eye
                canvas.paste(Image.fromarray(use[0]).resize((184, 184)), (876, 500))
                if trial.camera == "palm":
                    canvas.paste(
                        Image.fromarray(trial.eye).resize((184, 184), Image.Resampling.NEAREST),
                        (1074, 500),
                    )
                else:
                    text(1166, 582, "PALM", 17, dim, "mm")
                text(1276, 523, "TARGET", 16, dim)
                text(1276, 562, f"{row['goal']:+.0f}°", 31, gold)
                text(1276, 615, "MEASURED", 16, dim)
                text(1276, 657, f"{row['angle']:+.1f}°", 29)
                label = {
                    "search": "Locate",
                    "settle": "Stabilize",
                    "orient": "Pregrasp",
                    "turn": "Turn",
                    "withdraw": "Withdraw",
                    "approach": "Approach",
                    "align": "Center",
                    "hold": "Release",
                }[row["phase"]]
                text(40, 743, label, 33)
                text(
                    40, 798, f"{row['time']:.2f} s    /    {row['pads']} pads in contact", 19, mint
                )
                for k in [-90, 0, 90]:
                    pen.line((418, 787 - 0.64 * k, 1400, 787 - 0.64 * k), fill="#334246", width=1)
                y = 787 - 0.64 * row["goal"]
                pen.line((418, y, 1400, y), fill=gold, width=2)
                points = [
                    (418 + 982 * i / max(180, len(history)), 787 - 0.64 * r["angle"])
                    for i, r in enumerate(history)
                ]
                if len(points) > 1:
                    pen.line(points, fill=mint, width=4)
                x, y = points[-1]
                pen.ellipse((x - 6, y - 6, x + 6, y + 6), fill=mint)
                if "tilt_deg" in trial.row:
                    text(40, 844, "JOINT POLICY   /   RGB-D   /   PPO", 15, mint)
                    x_tilt, y_tilt = trial.row["tilt_deg"]
                    text(
                        40,
                        872,
                        f"RAISE {trial.row['lift_mm']:.1f} mm    TILT {x_tilt:+.1f}°  {y_tilt:+.1f}°",
                        15,
                        dim,
                    )
                else:
                    text(40, 852, "FULL ARM   /   PALM RGB   /   PPO", 15, dim)
                if number == 1 and row["pads"] == 2 and best < 4:
                    best += 1
                    if best == 4:
                        canvas.save(self.path.with_suffix(".jpg"), quality=93)
                raw = canvas.tobytes()
                for _ in range(10 if row["step"] == 0 else 1):
                    self.proc.stdin.write(raw)

            t.frame = tick
            result = t.run()
            return result
