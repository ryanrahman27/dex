"""Object-independent, goal-conditioned contact controller."""

from pathlib import Path

import numpy as np

from .joint_policy import Network

CONTACT = Path(__file__).parent / "checkpoints" / "console" / "contact.npz"


class Contact:
    def __init__(self, path=CONTACT):
        self.net = Network(path)

    def __call__(self, error, gap, effort, aperture):
        e = error * 1000
        g = gap * 1000
        inp = np.array(
            [
                e / 40,
                np.tanh(e / 3),
                g / 34,
                effort / 0.034,
                aperture / 0.034,
                np.tanh((g - aperture * 1000) / 2),
            ]
        )
        delta, jaw, finish = self.net(inp)
        return (
            float(0.003 * np.tanh(delta)),
            float(np.clip(0.020 * jaw, -0.004, 0.034)),
            bool(finish > 0),
        )
