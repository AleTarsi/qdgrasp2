"""The device every tensor and the Genesis simulation run on, chosen once.

CUDA when torch can use it, otherwise the CPU (much slower, but it runs). Set QDGRASP_DEVICE=cpu or
QDGRASP_DEVICE=cuda to force one; forcing cuda on a machine without a usable GPU raises.
"""
import os

import torch


def _select_device() -> torch.device:
    forced = os.environ.get("QDGRASP_DEVICE", "").strip().lower()
    if forced not in ("", "cpu", "cuda"):
        raise ValueError(f"QDGRASP_DEVICE must be 'cpu' or 'cuda', not {forced!r}")
    if forced == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("QDGRASP_DEVICE=cuda, but torch cannot use CUDA on this machine")
    if forced:
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE: torch.device = _select_device()


def genesis_backend():
    """The Genesis backend matching DEVICE: gs.gpu on CUDA, gs.cpu otherwise."""
    import genesis as gs
    return gs.gpu if DEVICE.type == "cuda" else gs.cpu
