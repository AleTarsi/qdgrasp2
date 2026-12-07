"""Scores of a simulated grasp, computed from the simulator's tensors (see scripts/evaluation.py)."""
import torch


def finger_settling_score(finger_qvel: torch.Tensor, finger_cmd_vel: torch.Tensor) -> torch.Tensor:
    """How far the closing fingers have come to rest, per grasp: 1 when every actuated finger joint has stopped
    (the fingers are firmly on the object, the grasp is terminated), 0 when they all still move at their commanded
    closing speed.

    finger_qvel, finger_cmd_vel: (N, ndof) measured joint velocities and the velocity commands that closed the hand.
    Each actuated joint (non-zero command) contributes |velocity| / |command|, capped at 1; the score is 1 minus their
    mean. Joints with a zero command (fingers the grasp mode leaves open) are ignored. The ratio has no units, so the
    same score works for slide and revolute joints and for every hand. A grasp with no actuated joint scores 1.
    """
    cmd_speed = finger_cmd_vel.abs()
    actuated = cmd_speed > 0
    speed_ratio = (finger_qvel.abs() / cmd_speed.clamp(min=1e-12)).clamp(max=1.0)
    speed_ratio = torch.where(actuated, speed_ratio, torch.zeros_like(speed_ratio))
    mean_ratio = speed_ratio.sum(dim=1) / actuated.sum(dim=1).clamp(min=1)
    return 1.0 - mean_ratio
