"""Offline paired ablations. Counts every image including rejected detections."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from deck_net import NAMES, RAILS, Finder, Slider
from deck_train import data


@torch.inference_mode()
def evaluate(args):
    net = Finder().cuda().eval()
    net.load_state_dict(torch.load(args.weights, weights_only=True, map_location="cuda"))
    slider = Slider().cuda().eval()
    slider.load_state_dict(
        torch.load(args.weights.with_name("sliders.pt"), weights_only=True, map_location="cuda")
    )
    rails = [NAMES.index(k) for k in RAILS]
    x, y = data(args.data, "cuda")
    torch.manual_seed(504)
    result = {}
    for label in ["rgb", "dark_noise", "mispaired", "blank"]:
        batches = []
        for i in range(0, len(x), 32):
            sample = x[i : i + 32]
            if label == "mispaired":
                sample = x[(torch.arange(i, i + len(sample)) + len(x) // 2) % len(x)]
            if label == "dark_noise":
                sample = torch.nn.functional.avg_pool2d(sample.float(), 3, 1, 1)
                sample = (sample * 0.48 + torch.randn_like(sample) * 16).clamp(0, 255)
            if label == "blank":
                sample = torch.zeros_like(sample)
            output = net.locate(sample)
            positions = slider(sample, output[3][:, rails]).clamp(-1, 1) * 33.0
            batches.append((*output, positions))
        xyz, prob, yaw, uv, positions = [torch.cat(v) for v in zip(*batches)]
        error = (xyz[:, :, :2] - y[:, :, 2:4]).norm(dim=-1) * 1000
        good = (prob >= 0.65) & (error <= 12)
        yawerr = (yaw - y[:, 0, -1]).abs().rad2deg()

        def pct(v):
            return np.round(np.percentile(v.cpu().numpy(), [50, 95, 99]), 3).tolist()

        result[label] = {
            "boards": len(x),
            "controls": good.numel(),
            "hits": int(good.sum()),
            "complete_boards": int(good.all(1).sum()),
            "xy_mm": pct(error),
            "yaw_deg": pct(yawerr),
            "pixel_error": pct((uv - y[:, :, :2]).norm(dim=-1)),
            "low_confidence": int((prob < 0.65).sum()),
            "slider_mm": pct((positions - y[:, rails, 5] * 1000.0).abs()),
            "hits_per_control": dict(zip(NAMES, good.sum(0).tolist())),
        }
        print(label, result[label], flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["data", "weights", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    evaluate(parser.parse_args())
