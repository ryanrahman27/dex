"""Spectator-only playback. All arm, cable and instrument poses come from the rollout."""

import imageio_ffmpeg
import mujoco as mj
from PIL import Image, ImageDraw

from .hanoi_media import font
from .instrument_orders import label
from .instrument_scene import SPAN, STROKE
from .workshop_media import lens, view


def caption(rgb, t, goal, phase, attempt, measured, done):
    frame = Image.fromarray(rgb)
    d = ImageDraw.Draw(frame, "RGBA")
    ink = (13, 18, 24, 226)
    d.rounded_rectangle((32, 28, 385, 81), 12, fill=ink)
    d.text((55, 55), "TAKU    /    04     CONTACT LAB", font=font(20), anchor="lm", fill="#f6efe2")
    d.rounded_rectangle((1020, 28, 1248, 81), 12, fill=ink)
    d.text((1224, 55), f"{t:05.1f} s   /   2×", font=font(20), anchor="rm", fill="#f3f1eb")
    d.rounded_rectangle((32, 586, 581, 688), 14, fill=ink)
    d.text((55, 617), goal, font=font(29), anchor="lm", fill="#ffffff")
    d.text(
        (55, 659),
        phase.upper().replace("_", " ") + f"     /     PASS {attempt}",
        font=font(18),
        anchor="lm",
        fill="#ffb271",
    )
    d.text((554, 617), measured, font=font(26), anchor="rm", fill="#99f2cc")
    d.text((554, 659), "MEASURED", font=font(16), anchor="rm", fill="#bac2ce")
    if done:
        d.rounded_rectangle((938, 625, 1248, 688), 12, fill=ink)
        d.text((1093, 657), "SEQUENCE VERIFIED", anchor="mm", font=font(20), fill="#99f2cc")
    return frame


class Film:
    def __init__(self):
        self.samples = []

    def record(self, b, actor):
        self.samples.append(
            (
                b.d.qpos.copy(),
                b.d.mocap_pos.copy(),
                b.d.time,
                actor.name,
                actor.target,
                actor.phase,
                actor.retry + 1,
            )
        )

    def write(self, b, row, path):
        if not self.samples:
            raise SystemExit("No movement to record")
        path.parent.mkdir(parents=True, exist_ok=True)
        output = imageio_ffmpeg.write_frames(
            str(path),
            (1280, 720),
            fps=25,
            codec="libx264",
            quality=7,
            macro_block_size=1,
            output_params=["-movflags", "+faststart", "-threads", "3"],
        )
        output.send(None)
        try:
            with mj.Renderer(b.m, 720, 1280) as camera:
                for i, (q, anchors, t, name, target, phase, attempt) in enumerate(
                    self.samples[::2] + self.samples[-1:]
                ):
                    last = i == (len(self.samples) + 1) // 2
                    b.d.qpos[:] = q
                    b.d.mocap_pos[:] = anchors
                    b.d.time = t
                    center = b.d.mocap_pos[
                        b.m.body(
                            {"dial": "dial_plate", "plug": "port", "fader": "track"}[name]
                        ).mocapid[0]
                    ].copy()
                    center[2] += 0.032
                    if name == "plug":
                        center[0] -= 0.053
                    if i < 18 or last:
                        lens(b.m, [0.71, -0.405, 1.395], [0.225, -0.19, 0.70], 27)
                    elif phase in ("reach", "park"):
                        lens(b.m, [0.65, -0.32, 1.34], [0.213, -0.19, 0.708], 27)
                    else:
                        offset = [0.155, -0.326, 0.27] if name == "plug" else [0.25, -0.15, 0.348]
                        lens(b.m, center + offset, center, 28)
                    mj.mj_forward(b.m, b.d)
                    if name == "plug":
                        plug = b.d.body("plug")
                        mm = (plug.xpos[0] + 0.048 * plug.xmat[0] - b.d.body("port").xpos[0]) * 1000
                        measured = f"{mm:+.1f} mm"
                    else:
                        joint, scale = ("tune", SPAN) if name == "dial" else ("trim", STROKE)
                        measured = f"{50 + 100 * b.d.joint(joint).qpos[0] / scale:.1f} / 100"
                    frame = caption(
                        view(b, camera),
                        t - 0.16,
                        label(name, target),
                        phase,
                        attempt,
                        measured,
                        last and row["success"],
                    )
                    for _ in range(30 if last else 1):
                        output.send(frame.tobytes())
        finally:
            output.close()
