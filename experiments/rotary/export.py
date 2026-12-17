"""Pack numeric parameters for the small NumPy runtime and frozen Lab evaluation."""

import argparse
from pathlib import Path

import numpy as np
import torch


def pack(actor, reader, out):
    arrays = {}
    for key, path in (("actor", actor), ("reader", reader)):
        params = torch.load(path, map_location="cpu", weights_only=True)
        for name, value in params.items():
            arrays[key + "." + name] = value.numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)


def restore(module, path, name, device):
    with np.load(path, allow_pickle=False) as params:
        weights = {k: torch.from_numpy(params[name + "." + k]) for k in module.state_dict()}
    module.load_state_dict(weights)
    return module.to(device).eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("actor", type=Path)
    p.add_argument("reader", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    pack(a.actor, a.reader, a.out)
