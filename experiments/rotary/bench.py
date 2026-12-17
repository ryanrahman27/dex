"""Isaac Lab 3.0 contact rig. The knob has viscous drag and no commanded torque."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
from fixture import make
from isaaclab import sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, instantiate
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--radius", type=float, default=0.022)
    p.add_argument("--style", type=int, choices=range(6), default=0)
    p.add_argument("--offset-mm", type=float, nargs=2, default=(0.0, 0.0))
    p.add_argument("--mu", type=float, default=1.1)
    p.add_argument("--lens", choices=["none", "warp", "rtx", "studio"], default="none")
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--pixels", type=int, default=96)
    p.add_argument("--out", type=Path, default=Path("runs/rotary"))
    add_launcher_args(p)
    return p


def config(args):
    if any(args.offset_mm) and args.lens not in ("warp", "rtx"):
        raise ValueError("Camera offset requires an Isaac camera")
    args.out.mkdir(parents=True, exist_ok=True)
    f = args.out.resolve()
    for key in ("gripper", "knob"):
        make(
            f / (key + ".usda"),
            key == "gripper",
            args.radius,
            args.style,
            args.mu,
            args.lens != "none",
        )

    def asset(name, drives):
        return ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/" + name,
            spawn=sim.UsdFileCfg(usd_path=str(f / (name + ".usda"))),
            actuators=drives,
        )

    @configclass
    class Scene(InteractiveSceneCfg):
        gripper = asset(
            "gripper",
            {
                "yaw": ImplicitActuatorCfg(
                    joint_names_expr=["yaw"], stiffness=2.0, damping=0.056, joint_effort_limit=0.45
                ),
                "jaw": ImplicitActuatorCfg(
                    joint_names_expr=[".*_slide"],
                    stiffness=540.0,
                    damping=7.0,
                    joint_effort_limit=10.0,
                ),
            },
        )
        knob = asset(
            "knob",
            {
                "dial": ImplicitActuatorCfg(
                    joint_names_expr=["dial"], stiffness=0.0, damping=0.0014, joint_effort_limit=1.0
                )
            },
        )
        light = AssetBaseCfg(
            prim_path="/World/Sun",
            spawn=sim.DistantLightCfg(intensity=2450.0),
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.3, 0.4, 0.0, 0.8660254)),
        )

    cfg = Scene(num_envs=args.count, env_spacing=0.6, replicate_physics=True)
    if args.lens in ("warp", "rtx"):
        from isaaclab.sensors import CameraCfg
        from isaaclab_newton.renderers import NewtonWarpRendererCfg
        from isaaclab_ov.renderers import OVRTXRendererCfg

        cfg.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/eye",
            width=args.pixels,
            height=args.pixels,
            data_types=["rgb"],
            renderer_cfg=NewtonWarpRendererCfg() if args.lens == "warp" else OVRTXRendererCfg(),
            offset=CameraCfg.OffsetCfg(
                pos=(args.offset_mm[0] / 1000, args.offset_mm[1] / 1000, 0.185),
                rot=(0.0, 0.0, 0.0, 1.0),
                convention="opengl",
            ),
            spawn=sim.PinholeCameraCfg(
                focal_length=26.0, horizontal_aperture=20.0, clipping_range=(0.012, 1.0)
            ),
        )
    return cfg


@contextmanager
def world(args):
    solver = MJWarpSolverCfg(
        njmax=32,
        nconmax=8,
        iterations=15,
        ls_iterations=40,
        impratio=10.0,
        cone="elliptic",
        integrator="implicitfast",
    )
    settings = sim.SimulationCfg(
        device=args.device,
        dt=1 / 240,
        render_interval=8,
        physics=NewtonCfg(solver_cfg=solver, num_substeps=1, use_cuda_graph=True),
    )
    cfg = config(args)
    with launch_simulation(settings, args):
        ctx = sim.SimulationContext(settings)
        scene = instantiate(cfg)
        ctx.reset()
        yield Rig(ctx, scene, args)


class Rig:
    def __init__(self, ctx, scene, args):
        self.ctx, self.scene, self.args = ctx, scene, args
        self.jaw, self.dial = scene["gripper"], scene["knob"]
        print("JOINTS", self.jaw.joint_names, self.dial.joint_names, flush=True)
        self.device = self.jaw.data.joint_pos.torch.device
        self.count = args.count
        self.y, self.l, self.r = [
            self.jaw.joint_names.index(name) for name in ("yaw", "left_slide", "right_slide")
        ]
        self.drive = torch.zeros_like(self.jaw.data.joint_pos.torch)
        self.radii = torch.full((self.count,), args.radius, device=self.device)
        self.studio = None
        self.frame_id = 0
        if args.lens == "studio":
            from optics import Studio

            self.studio = Studio(args.radius, args.pixels, warm=args.warm)

    def randomize(self):
        """Update the actual per-world MJWarp contact models during physics-only PPO."""
        import warp as wp
        from isaaclab_newton.physics import NewtonManager

        if self.args.lens != "none":
            raise ValueError("Visual runs require matching authored collision and render geometry")
        m = NewtonManager._solver.mjw_model
        size = wp.to_torch(m.geom_size)
        if size.shape != (self.count, 3, 3) or m.geom_type.numpy().tolist() != [6, 6, 2]:
            raise ValueError("Expected two box pads and one spherical contact surface")
        radii = torch.empty_like(size[:, 2, 0]).uniform_(0.017, 0.026)
        mu = torch.empty_like(radii).uniform_(0.45, 1.45)
        size[:, 2, 0] = radii
        wp.to_torch(m.geom_rbound)[:, 2] = radii
        wp.to_torch(m.geom_friction)[:, :, 0] = mu[:, None]
        wp.to_torch(m.dof_damping)[:, 3].uniform_(0.0, 0.0024)
        self.radii = radii
        return radii

    def reset(self, theta):
        for asset in (self.jaw, self.dial):
            q = torch.zeros_like(asset.data.joint_pos.torch)
            asset.write_joint_velocity_to_sim_index(velocity=q.clone())
            if asset is self.dial:
                q[:, 0] = theta
            asset.write_joint_position_to_sim_index(position=q)
        self.drive.zero_()
        self.scene.reset()
        self.scene.update(1 / 240)

    def state(self):
        q = self.jaw.data.joint_pos.torch
        v = self.jaw.data.joint_vel.torch
        return torch.stack(
            [
                q[:, self.y],
                v[:, self.y],
                0.034 + (q[:, self.l] - q[:, self.r]) / 2,
                self.dial.data.joint_pos.torch[:, 0],
                self.dial.data.joint_vel.torch[:, 0],
            ],
            dim=1,
        )

    def step(self, yaw, inward, render=False):
        self.drive[:, self.y] = yaw
        # Rate-limit the motor setpoint to 90 mm/s in either direction.
        target = self.drive[:, self.r] + (inward - self.drive[:, self.r]).clamp(-0.003, 0.003)
        self.drive[:, self.l] = -target
        self.drive[:, self.r] = target
        self.jaw.actuators.target_command.set_position_index(value=self.drive)
        self.scene.write_data_to_sim()
        for _ in range(8):
            self.ctx.step(render=False)
        if render and self.studio is None:
            self.ctx.render()
        self.scene.update(1 / 30)
        return self.state()

    def image(self):
        if self.studio:
            import numpy as np

            poses = self.state()[:, [3, 0, 2]].cpu().numpy()
            frames = [
                self.studio.frame(*pose, spp=self.args.spp, seed=self.frame_id + i)
                for i, pose in enumerate(poses)
            ]
            self.frame_id += len(frames)
            return torch.from_numpy(np.stack(frames)).to(self.device)
        rgb = self.scene["camera"].data.output["rgb"]
        if not isinstance(rgb, torch.Tensor):
            rgb = rgb.torch
        return rgb[..., :3].clone()


def smoke(a):
    with world(a) as b:
        if b.count < 2:
            raise ValueError("Contact smoke test needs two or more worlds")
        x = torch.zeros(b.count, device=b.device)
        x[1::2] = 1.0
        b.reset(torch.linspace(-1, 1, b.count, device=b.device))
        for t in range(31):
            s = b.step(
                torch.full_like(x, min(0.75, max(0, t - 8) * 0.05)),
                x * (0.019 if t < 24 else 0),
                a.lens != "none",
            )
            if t % 5 == 0:
                print("STEP", t, s[:2].cpu().numpy().round(4), flush=True)
            if t == 15:
                assert abs(s[1, 2].item() - a.radius) < 0.001
        if a.lens != "none":
            from PIL import Image

            rgb = b.image()
            print("CAMERA", rgb.shape, rgb.min(), rgb.max(), flush=True)
            Image.fromarray(rgb[0].cpu().numpy()).save(a.out / "frame.png")
        assert abs(s[0, 3].item() + 1) < 0.02 and s[1, 3].item() > -1 + 2 / (b.count - 1) + 0.25
        if a.lens == "none":
            r = b.randomize()
            b.reset(torch.zeros_like(r))
            for _ in range(14):
                s = b.step(torch.zeros_like(r), torch.full_like(r, 0.022))
            miss = (s[:, 2] - r).abs().max()
            print("Randomized contact max compression (mm)", float(miss * 1000))
            assert miss < 0.001


if __name__ == "__main__":
    smoke(options().parse_args())
