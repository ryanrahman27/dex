"""Observer-only camera, station labels and a time-based replay of real rollouts."""

from functools import lru_cache
from math import radians, tan

import imageio_ffmpeg
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from .hanoi import LEVEL, PADS, PIECES
from .hanoi_goals import length


@lru_cache
def font(size):
    for name in ("DejaVuSans-Bold.ttf", "C:/Windows/Fonts/seguisb.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def preview(b, r):
    r.update_scene(b.d, camera="hanoi_view")
    frame = Image.fromarray(r.render())
    w, h = frame.size
    draw = ImageDraw.Draw(frame)
    camera = b.d.camera("hanoi_view")
    focal = h / (2 * tan(radians(b.m.camera("hanoi_view").fovy[0]) / 2))
    for pad in PADS:
        point = b.d.geom(pad).xpos + [0.094, 0, LEVEL - b.d.geom(pad).xpos[2]]
        x, y, z = (point - camera.xpos) @ camera.xmat.reshape(3, 3)
        pos = (round(w / 2 - focal * x / z), round(h / 2 + focal * y / z))
        draw.text(
            pos,
            pad,
            fill="white",
            font=font(w // 48),
            anchor="mm",
            stroke_width=2,
            stroke_fill="#182027",
        )
    return frame


class Film:
    def __init__(self):
        self.frames = {}
        self.move = 0

    def record(self, b, actor):
        if actor.skill == "lift" and actor.frames == 0:
            self.move += 1
        index = round((b.d.time - 0.14) / 0.04)
        self.frames[index] = (b.d.qpos.copy(), b.d.time, self.move, actor.skill)

    def write(self, b, row, path):
        # Only after the episode, adjust the observer lighting for the export.
        if not self.frames:
            raise ValueError("No moves to export")
        path.parent.mkdir(parents=True, exist_ok=True)
        b.m.geom("worktop").rgba[:3] = [0.20, 0.215, 0.23]
        b.m.geom("floor").rgba[:3] = [0.05, 0.06, 0.08]
        b.m.vis.headlight.ambient[:] = 0.31
        b.m.vis.headlight.diffuse[:] = 0.34
        b.m.light_diffuse[:] = [0.71, 0.70, 0.67]
        b.m.light_castshadow[:] = True
        w, h = 1280, 720
        output = imageio_ffmpeg.write_frames(
            str(path),
            (w, h),
            fps=25,
            codec="libx264",
            quality=7,
            macro_block_size=1,
            output_params=["-movflags", "+faststart", "-threads", "3"],
        )
        output.send(None)
        total = length(row["start"], row["goals"])
        try:
            with mj.Renderer(b.m, height=h, width=w) as renderer:
                samples = list(self.frames.values())
                # Two 40 ms pose samples per frame. Hold the actual last pose for one second.
                for q, t, k, skill in samples[:-1:2] + [samples[-1]]:
                    b.d.qpos[:] = q
                    b.d.time = t
                    mj.mj_forward(b.m, b.d)
                    frame = preview(b, renderer)
                    draw = ImageDraw.Draw(frame, "RGBA")
                    draw.rectangle((0, 0, w, 77), fill=(10, 15, 19, 232))
                    draw.text(
                        (36, 34), "TAKU    /    HANOI", font=font(22), anchor="lm", fill="#e6eeea"
                    )
                    m = row["moves"][k - 1]
                    color = ("#ff684f", "#58e29a", "#78abff")[PIECES.index(m["piece"])]
                    label = f"{k:02d} / {total:02d}      {skill.upper()}   {m['piece'].upper()}      {m['from']} → {m['to']}"
                    draw.text((w // 2, 34), label, font=font(23), anchor="mm", fill=color)
                    draw.text(
                        (w - 36, 34),
                        f"{t - 0.14:05.1f} s    /    2×",
                        font=font(21),
                        anchor="rm",
                        fill="#d1dcd9",
                    )
                    for i in range(total):
                        draw.rectangle(
                            (w * i / total, 72, w * (i + 1) / total - 3, 76),
                            fill=color if i == k - 1 else "#c4d4d0" if i < k - 1 else "#384348",
                        )
                    output.send(frame.tobytes())
                draw.rectangle((0, 0, w, 76), fill="#10221f")
                draw.text(
                    (w // 2, 38),
                    f"COMPLETE     /     {2 * total} SKILLS VERIFIED"
                    if row["success"]
                    else row["failure"],
                    font=font(24),
                    fill="#a2f0ce",
                    anchor="mm",
                )
                for _ in range(25):
                    output.send(frame.tobytes())
        finally:
            output.close()
