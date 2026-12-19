"""Isolate the nonblocking spectator camera from the motor clock."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import mujoco as mj


class Cancelled(Exception):
    pass


@contextmanager
def preview_stream(bench, publish):
    """Render copied poses on one GL thread. Never queue a backlog of stale frames."""
    # The model is read-only after episode setup. Physics and preview have separate data.
    view = SimpleNamespace(m=bench.m, d=mj.MjData(bench.m))
    with ThreadPoolExecutor(max_workers=1) as worker:
        camera = worker.submit(mj.Renderer, bench.m, height=450, width=800).result()
        pending = None

        def render(qpos, pads, rotations, stamp):
            view.d.qpos[:] = qpos
            view.d.mocap_pos[:] = pads
            view.d.mocap_quat[:] = rotations
            view.d.time = stamp
            mj.mj_forward(view.m, view.d)
            publish(view, camera)

        def submit(wait=False):
            nonlocal pending
            if pending is not None:
                if not wait and not pending.done():
                    return
                pending.result()
            d = bench.d
            pending = worker.submit(
                render, d.qpos.copy(), d.mocap_pos.copy(), d.mocap_quat.copy(), d.time
            )
            if wait:
                pending.result()

        try:
            yield submit
        finally:
            worker.submit(camera.close).result()
