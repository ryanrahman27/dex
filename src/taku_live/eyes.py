"""Synchronized low-resolution RGB observations from the table and wrist."""

import mujoco as mj
import numpy as np

from .servo import SIZE


def capture(renderer, data, *, label_id=None):
    option = mj.MjvOption()
    option.geomgroup[2] = 0
    option.geomgroup[3] = 1
    images = []
    masks = []
    for camera in ("servo", "wrist"):
        renderer.update_scene(data, camera=camera, scene_option=option)
        flags = renderer.scene.flags
        shadow = mj.mjtRndFlag.mjRND_SHADOW
        prev = flags[shadow]
        try:
            flags[shadow] = 0
            images.append(renderer.render())
            if label_id is not None:
                renderer.enable_segmentation_rendering()
                try:
                    ids = renderer.render()
                    masks.append(
                        (ids[:, :, 0] == label_id) & (ids[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM))
                    )
                finally:
                    renderer.disable_segmentation_rendering()
        finally:
            flags[shadow] = prev
    rgb = np.stack(images)
    if rgb.shape != (2, SIZE, SIZE, 3):
        raise ValueError("Expected two square policy views")
    return rgb if label_id is None else (rgb, np.stack(masks))
