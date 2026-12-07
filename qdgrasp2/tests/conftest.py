"""The tests build every hand, whatever the active setup: they read the hands' parameters from tests/data/end_effectors/
instead of config/<setup>/end_effector.yaml, which holds only the setup's own hand."""
import os

import pytest
import yaml

import qdgrasp2.gripper
from qdgrasp2.utils import parse_end_effector_params

HAND_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "end_effectors")

def load_test_hand_params(end_effector_id):
    with open(os.path.join(HAND_DATA_DIR, f"{end_effector_id}.yaml")) as f:
        return parse_end_effector_params(yaml.safe_load(f))

@pytest.fixture(autouse=True)
def hands_from_test_data(monkeypatch):
    monkeypatch.setattr(qdgrasp2.gripper, "get_end_effector_params", load_test_hand_params)
