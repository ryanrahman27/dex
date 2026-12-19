"""Trace actual 25 Hz state, skill decisions and actuator controls without desktop capture."""

import json
from pathlib import Path
from time import monotonic_ns

import imageio_ffmpeg
import mujoco as mj
import numpy as np

from .scene import CAMERAS, compile_scene
from .servo import SIZE, servo_view


class Recorder:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.events = (self.folder / "events.jsonl").open("w", encoding="utf8")
        self.frames = (self.folder / "frames.jsonl").open("w", encoding="utf8")

    def start(self, rt):
        w = rt.world
        meta = {
            "version": 1,
            "seed": w.seed,
            "scene": "sort_table",
            "mode": rt.mode,
            "engine": mj.mj_versionString(),
            "backend": rt.backend,
            "moving_trays": rt.moving_trays,
            "hz": 25,
            "parameters": {k: v.tolist() for k, v in rt.params.items()},
            "actuators": [w.m.actuator(i).name for i in range(w.m.nu)],
            "joints": [w.m.joint(i).name for i in range(w.m.njnt)],
            "cameras": {
                n: {
                    "fovy": float(w.m.cam_fovy[w.m.camera(n).id]),
                    "body": w.m.body(w.m.cam_bodyid[w.m.camera(n).id]).name,
                    "position": w.m.cam_pos[w.m.camera(n).id].tolist(),
                    "quat": w.m.cam_quat[w.m.camera(n).id].tolist(),
                }
                for n in CAMERAS
            },
        }
        if rt.adaptive:
            meta["adaptive_weights"] = {key: value.tolist() for key, value in rt.adaptive.p.items()}
        if rt.encoder:
            meta["servo_weights"] = {
                key: value.tolist() for key, value in rt.encoder.params.items()
            }
        (self.folder / "episode.json").write_text(json.dumps(meta, indent=2) + "\n")
        self.sample(rt)

    def event(self, event):
        self.events.write(json.dumps(event) + "\n")
        self.events.flush()

    def claim(self, event, data):
        """Save an exact decision-time snapshot for a separate offline evaluator."""
        snapshot = {
            "generation": event["generation"],
            "sim_time": event["sim_time"],
            "goals": event["goals"],
            "qpos": data.qpos.tolist(),
            **({"mocap_pos": data.mocap_pos.tolist()} if data.mocap_pos.size else {}),
            "qvel": data.qvel.tolist(),
        }
        with (self.folder / "claims.jsonl").open("a", encoding="utf8") as output:
            output.write(json.dumps(snapshot) + "\n")

    def sample(self, rt):
        w, a = rt.world, rt.active
        state = {
            "sim_time": w.d.time,
            "wall_ns": monotonic_ns(),
            "qpos": w.d.qpos.tolist(),
            **({"mocap_pos": w.d.mocap_pos.tolist()} if w.m.nmocap else {}),
            "qvel": w.d.qvel.tolist(),
            "tip": w.tip.tolist(),
            "held": w.held,
            "execution_id": a.id if a else None,
            "phase": a.policy.phase if a else None,
            "goal_xyz": a.policy.command.tolist() if a and a.policy.command is not None else None,
            "desired": w.desired.tolist(),
            "reference": w.reference.tolist(),
            "ctrl": w.d.ctrl.tolist(),
        }
        if rt.encoder and a:
            state["servo"] = {
                "frames": a.policy.frames,
                "updates": a.policy.updates,
                "tracking": a.policy.tracking,
                "inference_ms": a.policy.inference_ms,
                "target_xy": a.policy.xy.tolist() if a.policy.xy is not None else None,
            }
            if rt.direct:
                state["servo"].update(gate=a.policy.gate, stop_score=a.policy.stop_score)
                if rt.adaptive and a.request.skill == "pick":
                    state["servo"].update(
                        retry_frame=a.policy.retry_frame, withdrawals=a.policy.withdrawals
                    )
                if rt.reactive and a.request.skill == "place":
                    state["servo"].update(
                        slot=a.policy.slot, adjustment_mm=round(a.policy.adjustment * 1000, 2)
                    )
        self.frames.write(json.dumps(state, separators=(",", ":")) + "\n")

    def close(self):
        self.frames.close()
        self.events.close()


def replay(folder, camera="overview", width=960, height=540):
    folder = Path(folder)
    metadata = json.loads((folder / "episode.json").read_text())
    model = compile_scene(movable=metadata.get("moving_trays", False))
    data = mj.MjData(model)
    if metadata["engine"] != mj.mj_versionString() or metadata["scene"] != "sort_table":
        raise ValueError("Replay scene or engine version mismatch")
    output = folder / f"{camera}.mp4"
    if camera == "servo":
        width = height = SIZE
    writer = imageio_ffmpeg.write_frames(
        str(output),
        (width, height),
        fps=metadata["hz"],
        codec="libx264",
        macro_block_size=1,
        quality=7,
        ffmpeg_log_level="error",
    )
    with (
        mj.Renderer(model, height=height, width=width) as renderer,
        (folder / "frames.jsonl").open() as trace,
    ):
        writer.send(None)
        try:
            for line in trace:
                frame = json.loads(line)
                data.qpos[:] = frame["qpos"]
                if model.nmocap:
                    data.mocap_pos[:] = frame["mocap_pos"]
                data.time = frame["sim_time"]
                mj.mj_forward(model, data)
                if camera == "servo":
                    image = servo_view(renderer, data)
                else:
                    renderer.update_scene(data, camera=camera)
                    image = renderer.render()
                writer.send(np.ascontiguousarray(image))
        finally:
            writer.close()
    return output
