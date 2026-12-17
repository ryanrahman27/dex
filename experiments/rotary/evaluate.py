"""Roll out a frozen actor and reader in closed loop, then score the shaft motion."""

import json
from pathlib import Path

import torch
from bench import options, world
from export import restore
from policy import actor, evaluate
from vision import Reader


def test(a):
    torch.manual_seed(a.seed)
    with world(a) as b:
        net = restore(actor(), a.weights, "actor", b.device)
        reader = restore(Reader(), a.weights, "reader", b.device)
        locator = None
        if a.locator:
            from locate import Locator

            locator = restore(Locator(), a.locator, "locator", b.device)
        trace = []

        def log(rig, state, target, t, action, estimate):
            trace.append(
                torch.cat([state, target[:, None], estimate[:, None], action], dim=1).cpu()
            )

        def camera(rgb):
            if a.blind:
                rgb = torch.zeros_like(rgb)
            if a.noise:
                rgb = (rgb.float() + torch.randn_like(rgb, dtype=torch.float32) * a.noise).clamp(
                    0, 255
                )
            return reader(rgb, locator(rgb) if locator is not None else None)

        result, rows = evaluate(
            b, net, episodes=a.episodes, vision=camera, trace=log if a.record else None, kick=a.kick
        )
        if a.kick:
            result.update(kick_rad_s=a.kick)
        if any(a.offset_mm):
            result.update(offset_mm=a.offset_mm)
        if a.locator:
            result.update(locator=True)
        result.update(
            seed=a.seed,
            style=a.style,
            radius=a.radius,
            friction=a.mu,
            noise=a.noise,
            blind=a.blind,
            lens=a.lens,
            pixels=a.pixels,
        )
        if a.lens == "studio":
            result.update(warm=a.warm, spp=a.spp, style="studio")
        if trace:
            torch.save(torch.stack(trace).reshape(a.episodes, -1, a.count, 9), a.out / "trace.pt")
        print("TEST", json.dumps(result))
        (a.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        torch.save(rows, a.out / "trials.pt")


if __name__ == "__main__":
    p = options()
    p.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "src/taku_live/checkpoints/rotary/weights.npz",
    )
    p.add_argument("--seed", type=int, default=4519)
    p.add_argument("--locator", type=Path)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--kick", type=float, default=0.0)
    a = p.parse_args()
    if a.lens == "none":
        p.error("Choose a camera with --lens")
    test(a)
