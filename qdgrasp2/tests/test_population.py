"""Biased random sampling in scripts/population.py: the regions it samples from, and the fingertip
conversion used to bin the parents."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from population import Population  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # the device Population uses
BOX_MIN = torch.tensor([-0.04, -0.05, -0.064], device=DEVICE)
BOX_MAX = torch.tensor([0.058, 0.053, 0.061], device=DEVICE)
CELL = (BOX_MAX - BOX_MIN) / 3
N = 5000

FRANKA_TOOL_T_EE = [0.0, 0.0, 0.1034]
UMI_TOOL_T_EE = [-0.07, 0.0, 0.095]


def fake_gripper(tool_t_ee):
    return SimpleNamespace(ee_params={
        "tool_t_ee": tool_t_ee,
        "ndof": 2,
        "qpos_init_min": [0.0, 0.0],
        "qpos_init_max": [0.04, 0.04],
        "qpos_mirror": ["", ""],
    })


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def points_in(lo, hi, n):
    return lo + torch.rand(n, 3, device=DEVICE) * (hi - lo)


def is_cell(corners, cell_min):
    """Rows of corners equal to cell_min on all axes."""
    return torch.isclose(corners, cell_min.expand_as(corners), rtol=0, atol=1e-6).all(dim=1)


def old_region_index(points, lo, hi, n):
    """The binning Archive.store used before: bucketize against limits[1:]. Correct only inside the box."""
    bins = []
    for axis in range(3):
        limits = torch.linspace(lo[axis], hi[axis], steps=n + 1, device=DEVICE)
        bins.append(torch.bucketize(points[:, axis].contiguous(), limits[1:]))
    return bins[0] * n ** 2 + bins[1] * n + bins[2]


@pytest.mark.parametrize("n", [3, 8])
def test_region_index_unchanged_inside_the_box(n):
    """Archive keys of grasps inside the box are the same as before the fix."""
    points = points_in(BOX_MIN, BOX_MAX, N)
    torch.testing.assert_close(Population.region_index(points, BOX_MIN, BOX_MAX, n),
                               old_region_index(points, BOX_MIN, BOX_MAX, n))


@pytest.mark.parametrize("n", [3, 8])
def test_region_index_clamps_points_outside_the_box(n):
    size = BOX_MAX - BOX_MIN
    points = points_in(BOX_MIN - size, BOX_MAX + size, N)  # most points outside on some axis
    region = Population.region_index(points, BOX_MIN, BOX_MAX, n)
    assert ((region >= 0) & (region < n ** 3)).all()
    # Same region as the point moved onto the nearest box face
    clamped = torch.maximum(torch.minimum(points, BOX_MAX), BOX_MIN)
    torch.testing.assert_close(region, Population.region_index(clamped, BOX_MIN, BOX_MAX, n))


def test_region_index_rotation_edges():
    """Euler angles exactly at, or by round-off just past, +-pi stay in the edge regions."""
    pi = torch.tensor(torch.pi, device=DEVICE)
    angles = torch.stack([torch.full((3,), -pi), torch.full((3,), pi), torch.full((3,), pi + 1e-6)])
    region = Population.region_index(angles, [-torch.pi] * 3, [torch.pi] * 3, 8)
    assert region.tolist() == [0, 8 ** 3 - 1, 8 ** 3 - 1]


def test_sampled_regions_are_grid_cells_inside_the_box():
    lo, hi = Population.bias_random_mutations(BOX_MIN, BOX_MAX, points_in(BOX_MIN, BOX_MAX, 50), N)
    assert (lo >= BOX_MIN - 1e-6).all() and (hi <= BOX_MAX + 1e-6).all()
    # Exactly one cell wide on every axis, so never zero width or reversed
    torch.testing.assert_close(hi - lo, CELL.expand_as(lo), rtol=0, atol=1e-6)
    # All 27 cells can be drawn
    assert len(torch.unique(lo, dim=0)) == 27


def test_fully_explored_cell_is_never_sampled():
    parents = points_in(BOX_MIN, BOX_MIN + CELL * 0.9, 30)  # all in the bottom corner cell
    lo, _ = Population.bias_random_mutations(BOX_MIN, BOX_MAX, parents, N)
    assert not is_cell(lo, BOX_MIN).any()


def test_parents_outside_the_box_count_in_the_edge_cell():
    parents = points_in(BOX_MAX + 0.05, BOX_MAX + 0.2, 30)  # beyond the max on all axes
    lo, _ = Population.bias_random_mutations(BOX_MIN, BOX_MAX, parents, N)
    assert not is_cell(lo, BOX_MAX - CELL).any()


@pytest.mark.parametrize("tool_t_ee", [FRANKA_TOOL_T_EE, UMI_TOOL_T_EE])
def test_fingertip_conversion_inverts_random_generation(tool_t_ee):
    """Random candidates are built from a fingertip point in the box; tool_to_ee_translation must give it back."""
    gripper = fake_gripper(tool_t_ee)
    bb = torch.stack((BOX_MIN, BOX_MAX)).repeat(N, 1, 1)
    w_t_obj = torch.zeros(N, 3, device=DEVICE)  # object at the origin: world frame == object frame
    w_q_obj = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE).repeat(N, 1)
    genomes = Population.generate_random_mutations(N, w_t_obj, w_q_obj, bb, gripper)

    wrists = genomes[:, Population.idx_translation()]
    tips = Population.tool_to_ee_translation(wrists, genomes[:, Population.idx_quaternion()], gripper)

    assert ((tips >= BOX_MIN - 1e-5) & (tips <= BOX_MAX + 1e-5)).all()
    dist = torch.linalg.norm(tips - wrists, dim=1)
    torch.testing.assert_close(dist, torch.full_like(dist, torch.tensor(tool_t_ee).norm().item()), rtol=0, atol=1e-5)


def test_biased_candidates_avoid_the_explored_cell():
    """End to end: parents whose fingertips are all in one cell steer new candidates out of it."""
    gripper = fake_gripper(FRANKA_TOOL_T_EE)
    bb = torch.stack((BOX_MIN, BOX_MAX)).repeat(N, 1, 1)
    w_t_obj = torch.zeros(N, 3, device=DEVICE)
    w_q_obj = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE).repeat(N, 1)

    # Parents: random grasps whose fingertips lie in the bottom corner cell
    corner_bb = torch.stack((BOX_MIN, BOX_MIN + CELL * 0.9)).repeat(50, 1, 1)
    parents = Population.generate_random_mutations(50, w_t_obj[:50], w_q_obj[:50], corner_bb, gripper)

    genomes = Population.generate_random_mutations(N, w_t_obj, w_q_obj, bb, gripper, parents)
    tips = Population.tool_to_ee_translation(
        genomes[:, Population.idx_translation()], genomes[:, Population.idx_quaternion()], gripper)
    in_corner = ((tips >= BOX_MIN - 1e-6) & (tips < BOX_MIN + CELL - 1e-6)).all(dim=1)
    assert not in_corner.any()
