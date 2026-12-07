"""finger_settling_score: 1 when the actuated fingers have stopped, 0 when they still close at commanded speed."""
import torch

from qdgrasp2.scores import finger_settling_score


def test_stopped_fingers_score_one_and_free_fingers_score_zero():
    cmd = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    qvel = torch.tensor([[0.0, 0.0], [-0.5, 0.5]])  # sign does not matter
    assert torch.allclose(finger_settling_score(qvel, cmd), torch.tensor([1.0, 0.0]))


def test_score_is_the_mean_over_actuated_joints_only():
    # Joints 2 and 3 are not actuated by the grasp mode: their velocity is ignored
    cmd = torch.tensor([[1.0, 2.0, 0.0, 0.0]])
    qvel = torch.tensor([[0.5, 0.0, 3.0, -3.0]])
    assert torch.allclose(finger_settling_score(qvel, cmd), torch.tensor([0.75]))  # 1 - mean(0.5, 0)


def test_same_score_for_slide_and_revolute_units():
    slide = finger_settling_score(torch.tensor([[0.1, 0.1]]), torch.tensor([[0.5, 0.5]]))      # m/s
    revolute = finger_settling_score(torch.tensor([[2.0, 2.0]]), torch.tensor([[10.0, 10.0]]))  # rad/s
    assert torch.allclose(slide, revolute)


def test_faster_than_command_is_capped_and_no_actuated_joint_scores_one():
    assert torch.allclose(finger_settling_score(torch.tensor([[5.0]]), torch.tensor([[1.0]])), torch.tensor([0.0]))
    assert torch.allclose(finger_settling_score(torch.tensor([[5.0, 1.0]]), torch.zeros(1, 2)), torch.tensor([1.0]))
