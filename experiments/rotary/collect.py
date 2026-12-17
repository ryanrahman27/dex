"""Render supervised views of random independent wrist and dial angles."""

import torch
from bench import options, world
from PIL import Image

if __name__ == "__main__":
    p = options()
    p.add_argument("--frames", type=int, default=48)
    p.add_argument("--seed", type=int, default=301)
    a = p.parse_args()
    if a.lens == "none":
        p.error("Choose --lens warp or rtx")
    torch.manual_seed(a.seed)
    with world(a) as b:
        images, angles = [], []
        for t in range(a.frames + 2):
            u = torch.rand((3, b.count), device=b.device)
            angle = (u[0] - 0.5) * 4.6
            b.reset(angle)
            q = b.drive.clone()
            q[:, b.y] = (u[1] - 0.5) * 4.6
            q[:, b.l] = (a.radius - 0.034) * u[2]
            q[:, b.r] = -q[:, b.l]
            b.jaw.write_joint_position_to_sim_index(position=q)
            b.drive.copy_(q)
            b.step(q[:, b.y], q[:, b.r], True)
            rgb = b.image()
            if t < 2:
                continue
            if t == 2 or t == a.frames + 1:
                print("SAMPLE", t, rgb.shape, rgb.dtype, int(rgb.max()), b.state()[:2], flush=True)
                Image.fromarray(rgb[0].cpu().numpy()).save(a.out / f"view-{t}.png")
            images.append(rgb.cpu())
            angles.append(b.state()[:, 3].cpu())
        x = torch.cat(images)
        assert x.float().std() > 3, "empty camera output"
        torch.save({"rgb": x, "theta": torch.cat(angles)}, a.out / "views.pt")
        print("SAVED", len(x), flush=True)
