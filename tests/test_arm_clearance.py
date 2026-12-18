"""Regression tests for the paired-filter collision guard."""

import numpy as np
import pytest

from experiments.isaac.arm_clearance import Clearance, cells, separation
from experiments.isaac.deck_domain import arrange
from taku_live.console_scene import Layout
from taku_live.joint_policy import rz


def test_paired_deck_keeps_both_channel_layouts_and_expands_center():
    for seed in range(64):
        before = arrange(Layout(seed, "loft"), seed)
        after = arrange(Layout(seed, "loft"), seed, wide=True)
        gap = after.centers["filterB"][1] - after.centers["filterA"][1]
        assert gap > 0.195
        np.testing.assert_array_equal(before.centers["cross"], after.centers["cross"])
        for side in "AB":
            key = "filter" + side
            for name in ("play", "cue", "loop", "jog", "pitch"):
                ref = before.centers[name + side] - before.centers[key]
                np.testing.assert_allclose(after.centers[name + side] - after.centers[key], ref)


def pair():
    # 169 mm wrist, tools separated by 210 mm. All other links are far away.
    guard = Clearance.__new__(Clearance)
    vertices = np.array([[-0.01, -0.0845, -0.01], [0.01, 0.0845, 0.01]])
    guard.boxes = [cells(vertices)] * 18
    guard.radii = np.full(18, 0.09)
    p = np.zeros((2, 18, 3))
    p[:, :9, 1], p[:, 9:, 1] = -1, 1
    p[:, 6, 1], p[:, 15, 1] = -0.105, 0.105
    r = np.tile(np.eye(3), (2, 18, 1, 1))
    return guard, p, r


def test_wrist_overlap_despite_tool_center_check():
    guard, p, r = pair()
    assert guard.verify(p, r)["lower_bound_mm"] > 40
    p[:, 6, 1], p[:, 15, 1] = -0.055, 0.055
    assert np.linalg.norm(p[0, 6] - p[0, 15]) > 0.09
    result = guard.verify(p, r)
    assert not result["passed"] and result["pair"] == ["link6", "left_link6"]


def test_all_mesh_vertices_inside_rotated_envelope():
    guard, p, r = pair()
    rng = np.random.default_rng(7441)
    vertices = rng.uniform(-0.1, 0.1, (750, 3))
    guard.boxes[6] = cells(vertices)
    r[1, 6] = rz(0.7)
    lo, hi = guard.bounds(p, r)
    actual = vertices @ r[1, 6].T + p[1, 6]
    assert np.all(actual >= lo[1, 6] - 1e-12)
    assert np.all(actual <= hi[1, 6] + 1e-12)


def test_nonadjacent_jaws_and_opposite_links_are_checked():
    from experiments.isaac.mesh_audit import adjacent

    assert adjacent("link0", "torso_body_link")
    assert adjacent("left_link6", "left_link8")
    assert adjacent("link1", "link2")
    assert not adjacent("link7", "link8")
    assert not adjacent("link6", "left_link7")
    assert not adjacent("link2", "torso_body_link")
    assert not adjacent("left_link4", "left_link6")


def test_endpoints_alone_do_not_establish_clearance():
    guard, p, r = pair()
    p[1, [6, 15]] = p[0, [15, 6]]
    assert separation(*guard.bounds(p, r)).min() > 0.04
    assert not guard.verify(p, r)["passed"]


def test_rotation_between_endpoints_and_invalid_trace():
    guard, p, r = pair()
    p[:, 6, 1], p[:, 15, 1] = -0.06, 0.06
    r[0, 6] = r[0, 15] = rz(-np.pi / 2)
    r[1, 6] = r[1, 15] = rz(np.pi / 2)
    assert separation(*guard.bounds(p, r)).min() > 0.09
    assert not guard.verify(p, r)["passed"]
    r[0, 6] *= -1
    with pytest.raises(ValueError, match="Invalid rigid"):
        guard.verify(p, r)
    with pytest.raises(ValueError, match="Incomplete"):
        guard.verify(p[:1], r[:1])
