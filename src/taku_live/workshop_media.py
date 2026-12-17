"""A separate spectator camera and time-sampled replay of measured motion."""

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .hanoi_media import font


def view(b, renderer, camera="workshop", *, shadows=True):
    renderer.update_scene(b.d, camera=camera)
    if not shadows:
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    for light in renderer.scene.lights[: renderer.scene.nlight]:
        light.ambient[:] *= [0.67, 0.74, 0.86]
        light.diffuse[:] *= [0.835, 0.79, 0.75]
        light.specular[:] *= 0.62
    return renderer.render()


def lens(m, eye, focus, fov):
    camera = m.camera("workshop")
    z = np.subtract(eye, focus)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    mj.mju_mat2Quat(camera.quat, np.stack([x, np.cross(z, x), z], 1).ravel())
    camera.pos[:] = eye
    camera.fovy[0] = fov


def angle(m, action, k, t, progress):
    if k == 1 and t < 1.56:
        return lens(m, [1.08 - 0.055 * t, -0.89 + 0.035 * t, 1.54], [0.105, -0.128, 1.005], 49)
    if action == "test_panel":
        return lens(m, [0.292 + 0.05 * progress, -0.64, 1.03], [0.222, -0.322, 0.675], 32)
    if action == "open_drawer" or action == "close_drawer":
        return lens(m, [0.492, -0.50 + 0.09 * progress, 1.086], [0.263, -0.131, 0.696], 31)
    if action.startswith("pick"):
        return lens(m, [0.679, -0.43 - 0.044 * progress, 1.26], [0.254, -0.179, 0.718], 31)
    if action.startswith("insert"):
        return lens(m, [0.329 + 0.045 * progress, -0.638, 1.115], [0.223, -0.251, 0.707], 33)
    return lens(m, [0.636, -0.536, 1.31], [0.237, -0.185, 0.71], 30)


def caption(rgb, step, count, action, t, verified=False):
    frame = Image.fromarray(rgb)
    draw = ImageDraw.Draw(frame, "RGBA")
    w, h = frame.size
    draw.rounded_rectangle((25, 24, 298, 75), radius=10, fill=(12, 18, 25, 222))
    draw.ellipse((44, 44, 55, 55), fill="#ff9150")
    draw.text((72, 49), "TAKU   /   STUDIO 03", anchor="lm", fill="#f8f5ee", font=font(18))
    draw.rounded_rectangle((w - 225, 24, w - 24, 75), radius=10, fill=(12, 18, 25, 222))
    draw.text((w - 43, 49), f"{t:05.1f} s    /    2×", anchor="rm", fill="#eff2ee", font=font(19))
    draw.rounded_rectangle((25, h - 102, 537, h - 25), radius=13, fill=(12, 18, 25, 232))
    draw.text((44, h - 69), f"{step:02d} / {count:02d}", anchor="lm", fill="#feb26e", font=font(21))
    label = action.replace("_", " ").capitalize()
    if action.startswith("insert_"):
        label = "Insert in socket " + action[7:]
    if action.startswith("store_"):
        label = "Store in pocket " + action[6:]
    if verified:
        label = "Assembly verified"
    draw.text(
        (170, h - 69), label, anchor="lm", fill="#b2ffda" if verified else "white", font=font(28)
    )
    for i in range(count):
        draw.rectangle(
            (44 + 474 * i / count, h - 42, 41 + 474 * (i + 1) / count, h - 39),
            fill="#90e1bc"
            if i < step - 1 or verified
            else "#ff9758"
            if i == step - 1
            else "#4d5657",
        )
    return frame


class Film:
    def __init__(self):
        self.frames = {}
        self.k = 0

    def record(self, b, actor):
        if actor.frames == 0:
            self.k += 1
        t = b.d.time - 0.18
        self.frames[round(t / 0.04)] = (b.d.qpos.copy(), t, self.k, actor.action)

    def write(self, b, row, path):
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
        steps = row["steps"]
        for i in range(3):
            b.m.geom(f"lamp_{i}").rgba[:3] = [0.21, 0.26, 0.24]
        output.send(None)
        try:
            with mj.Renderer(b.m, height=720, width=1280) as renderer:
                samples = list(self.frames.values())
                for q, t, k, action in samples[:-1:2] + [samples[-1]]:
                    b.d.time = t + 0.18
                    b.d.qpos[:] = q
                    angle(b.m, action, k, t, t / samples[-1][1])
                    mj.mj_forward(b.m, b.d)
                    frame = caption(view(b, renderer), k, len(steps), action, t)
                    output.send(frame.tobytes())
                if row["test"] and row["success"]:
                    for i in range(3):
                        b.m.geom(f"lamp_{i}").rgba[:3] = [0.15, 1.0, 0.40]
                lens(b.m, [0.355, -0.61, 1.034], [0.225, -0.31, 0.672], 33)
                mj.mj_forward(b.m, b.d)
                final = caption(
                    view(b, renderer),
                    len(steps),
                    len(steps),
                    steps[-1]["action"],
                    t,
                    row["success"],
                )
                for _ in range(33):
                    output.send(final.tobytes())
        finally:
            output.close()
