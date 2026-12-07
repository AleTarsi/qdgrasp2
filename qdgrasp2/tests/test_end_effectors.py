"""Finger order conversion between the simulator (joint_names order in end_effector.yaml) and the archive genome."""
import numpy as np
import torch

from qdgrasp2.end_effectors import create_gripper
import yaml

from conftest import HAND_DATA_DIR
from qdgrasp2.utils import parse_end_effector_params


def test_allegro_archive_order_is_thumb_first():
    gripper = create_gripper("wonik_allegro_hand")
    names = gripper.ee_params["joint_names"]
    q = torch.arange(16, dtype=torch.float32).unsqueeze(0)  # value i = joint names[i]
    archived = gripper.finger_qpos_to_archive_order(q)[0].long().tolist()
    assert [names[i] for i in archived] == names[12:16] + names[0:12]
    assert names[archived[0]].startswith("th")


def test_allegro_order_round_trip():
    gripper = create_gripper("wonik_allegro_hand")
    q = torch.rand(5, 16)
    assert torch.equal(gripper.finger_qpos_from_archive_order(gripper.finger_qpos_to_archive_order(q)), q)
    q_np = np.random.rand(5, 16)  # numpy arrays work too
    assert np.array_equal(gripper.finger_qpos_from_archive_order(gripper.finger_qpos_to_archive_order(q_np)), q_np)


def test_parallel_grippers_keep_the_order():
    for ee in ("franka_hand", "UMI"):
        gripper = create_gripper(ee)
        q = torch.rand(3, gripper.ee_params["ndof"])
        assert torch.equal(gripper.finger_qpos_to_archive_order(q), q)
        assert torch.equal(gripper.finger_qpos_from_archive_order(q), q)


# ---- Gripper settings and the rule that the code never tests a hand by name ----
import os
import re
import types

import pytest

from qdgrasp2.end_effectors import GRIPPER_CLASSES, Gripper, ParallelGripper, get_gripper_class

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def _available_hands():
    """Every registered hand: the tests read their parameters from tests/data/end_effectors/ (conftest.py)."""
    return sorted(GRIPPER_CLASSES)


@pytest.mark.parametrize("ee", sorted(GRIPPER_CLASSES))
def test_every_registered_hand_has_test_data(ee):
    assert os.path.exists(os.path.join(HAND_DATA_DIR, f"{ee}.yaml"))


@pytest.mark.parametrize("setup", sorted(os.listdir(os.path.join(REPO, "config"))))
def test_each_setup_specifies_its_own_hand(setup):
    """config/<setup>/end_effector.yaml holds one hand, the one qd_params.yaml selects, with every parameter set."""
    folder = os.path.join(REPO, "config", setup)
    with open(os.path.join(folder, "qd_params.yaml")) as f:
        end_effector_id = yaml.safe_load(f)["end_effector_id"]
    with open(os.path.join(folder, "end_effector.yaml")) as f:
        hands = yaml.safe_load(f)
    assert list(hands) == [end_effector_id]
    parse_end_effector_params(hands[end_effector_id])  # raises on a missing parameter


def test_asking_for_another_hand_names_the_setup_hand(monkeypatch, tmp_path):
    import qdgrasp2.utils as utils
    (tmp_path / "end_effector.yaml").write_text("franka_hand:\n  ndof: 2\n")
    monkeypatch.setattr(utils, "config_path", lambda name: str(tmp_path / name))
    with pytest.raises(ValueError, match="'franka_hand', not 'UMI'"):
        utils.get_end_effector_params("UMI")


@pytest.mark.parametrize("ee", sorted(GRIPPER_CLASSES))
def test_every_registered_class_sets_the_required_settings(ee):
    cls = GRIPPER_CLASSES[ee]
    assert issubclass(cls, Gripper)
    for name in cls._REQUIRED_SETTINGS:
        assert getattr(cls, name) is not None, f"{cls.__name__} does not set {name}"


def test_every_hand_builds():
    for ee in _available_hands():
        gripper = create_gripper(ee)
        modes = gripper.get_random_grasp_modes(7)
        assert modes.shape == (7, 1) and int(modes.max()) < gripper.number_of_grasp_modes
        assert gripper.get_random_close_forces(7, modes, norm=1.0).shape == (7, gripper.ee_params["ndof"])


def test_unknown_hand_names_the_known_ones():
    with pytest.raises(ValueError, match="franka_hand"):
        get_gripper_class("no_such_hand")


def test_export_finger_qpos():
    assert GRIPPER_CLASSES["franka_hand"].export_finger_qpos([0.03, 0.03]) == [0.03]  # mirrored fingers: one value
    assert GRIPPER_CLASSES["UMI"].export_finger_qpos([0.02, 0.02]) == [0.02, 0.02]
    assert GRIPPER_CLASSES["wonik_allegro_hand"].export_finger_qpos(list(range(16))) == list(range(16))


def _geom(link, shape):
    return types.SimpleNamespace(link=types.SimpleNamespace(name=link), type=types.SimpleNamespace(name=shape))


def test_geom_selection():
    for ee in _available_hands():
        gripper = create_gripper(ee)
        link = gripper.ee_params["link_names"][0]
        assert not gripper.is_contact_geom(_geom("not_a_finger_link", "BOX"))
        for shape in ("BOX", "CAPSULE", "MESH"):
            expected_contact = gripper.contact_geom_type in (None, shape)
            expected_tip = gripper.tip_geom_type in (None, shape)
            assert gripper.is_contact_geom(_geom(link, shape)) == expected_contact
            assert gripper.is_tip_geom(_geom(link, shape)) == expected_tip


def test_missing_setting_is_reported():
    class Incomplete(ParallelGripper):  # forgets contacts_per_grasp
        pass
    with pytest.raises(TypeError, match="contacts_per_grasp"):
        Incomplete("franka_hand")


def test_no_code_tests_a_hand_by_name():
    """Hand-specific behaviour belongs in the Gripper classes: comparing end_effector_id with a hand's name elsewhere
    breaks silently when a hand is added or renamed."""
    names = "|".join(re.escape(ee) for ee in GRIPPER_CLASSES)
    pattern = re.compile(rf"""(==|!=|\bin\b)\s*[\[\(]?\s*["']({names})["']|["']({names})["']\s*(==|!=)""")
    offenders = []
    for folder in ("scripts", os.path.join("qdgrasp2", "src"), os.path.join("qdgrasp2", "debug")):
        for root, _, files in os.walk(os.path.join(REPO, folder)):
            for name in files:
                if name.endswith(".py"):
                    path = os.path.join(root, name)
                    for n, line in enumerate(open(path), 1):
                        if pattern.search(line) and not line.lstrip().startswith("#"):
                            offenders.append(f"{os.path.relpath(path, REPO)}:{n}: {line.strip()}")
    assert not offenders, "Move these into the Gripper classes:\n" + "\n".join(offenders)


# ---- Joints that the grasp mode does not actuate start at 0 ----
def test_unactuated_joints_have_zero_commands():
    for ee in _available_hands():
        gripper = create_gripper(ee)
        modes = torch.arange(gripper.number_of_grasp_modes).unsqueeze(1)
        forces = gripper.get_random_close_forces(len(modes), modes, norm=1.0).cpu()
        mask = gripper.unactuated_joints_mask(modes).cpu()
        assert (forces[mask] == 0).all()


def test_allegro_zeroes_only_idle_fingers():
    gripper = create_gripper("wonik_allegro_hand")
    modes = torch.arange(gripper.number_of_grasp_modes).unsqueeze(1)
    mask = gripper.unactuated_joints_mask(modes).cpu()
    expected = torch.zeros(8, 16, dtype=torch.bool)
    expected[6:8, 4:12] = True  # modes 6 and 7: middle and ring fingers
    assert torch.equal(mask, expected)


def test_zero_unactuated_joints():
    gripper = create_gripper("wonik_allegro_hand")
    modes = torch.tensor([[6], [7], [0]])
    q = torch.full((3, 16), 0.5)
    zeroed = gripper.zero_unactuated_joints(q, modes)
    assert zeroed[:2, 4:12].eq(0).all()  # middle and ring fingers straight
    assert zeroed[:2, :4].eq(0.5).all() and zeroed[:2, 12:].eq(0.5).all()  # index and thumb unchanged
    assert zeroed[2].eq(0.5).all()  # mode 0 closes every finger
    assert torch.equal(q, torch.full((3, 16), 0.5))  # the input is not changed


def test_parallel_grippers_actuate_every_joint():
    for ee in ("franka_hand", "UMI"):
        gripper = create_gripper(ee)
        q = torch.rand(4, gripper.ee_params["ndof"])
        assert torch.equal(gripper.zero_unactuated_joints(q, gripper.get_random_grasp_modes(4)), q)
