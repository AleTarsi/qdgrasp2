"""Quaternion utilities backed by roma (https://naver.github.io/roma/).

All quaternions here are WXYZ (scalar first), the Genesis convention. roma uses XYZW, so every
function converts at the boundary. Inputs are a single quaternion (4,) or a batch (N, 4).
"""
import roma
import torch


def _xyzw(q: torch.Tensor) -> torch.Tensor:
    return roma.quat_wxyz_to_xyzw(q)


def _wxyz(q: torch.Tensor) -> torch.Tensor:
    return roma.quat_xyzw_to_wxyz(q)


def _check_dtype(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
    """Both operands must have the same dtype (roma requires it). Nothing is cast here on purpose: convert where the
    data enters torch (e.g. torch.as_tensor(x, dtype=torch.float32)) so the pipeline stays in one dtype."""
    if a.dtype != b.dtype:
        raise TypeError(f"{name} got {a.dtype} and {b.dtype}: convert the inputs to one dtype where they are created")


def _match_batch(name: str, q: torch.Tensor, other: torch.Tensor):
    """Shape rule: a single quaternion takes a single (or (1, k)) other operand,
    a batch of quaternions is broadcast against a single other operand. Both must have the same dtype."""
    _check_dtype(name, q, other)
    if q.ndim == 1 and other.ndim > 1:
        other = other.squeeze(0)
    batch = torch.broadcast_shapes(q.shape[:-1], other.shape[:-1])
    return q.expand(batch + q.shape[-1:]), other.expand(batch + other.shape[-1:])


def quat_rotate_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector(s) v (3,) / (N, 3) by unit quaternion(s) q."""
    q, v = _match_batch("quat_rotate_torch", q, v)
    return roma.quat_action(_xyzw(q), v, is_normalized=True)


def quat_conjugate_torch(q: torch.Tensor) -> torch.Tensor:
    return _wxyz(roma.quat_conjugation(_xyzw(q)))


def quat_mult_torch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product q1 * q2."""
    q1, q2 = _match_batch("quat_mult_torch", q1, q2)
    return _wxyz(roma.quat_product(_xyzw(q1), _xyzw(q2)))


def batch_quat_mult_torch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """All pairwise products: q1 (N, 4), q2 (M, 4) -> (N, M, 4), out[i, j] = q1[i] * q2[j]."""
    _check_dtype("batch_quat_mult_torch", q1, q2)
    a, b = torch.broadcast_tensors(_xyzw(q1)[:, None], _xyzw(q2)[None, :])
    return _wxyz(roma.quat_product(a, b))


def quat_to_rotvec_torch(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion to rotation vector, with rotation angle in [0, pi]."""
    return roma.unitquat_to_rotvec(_xyzw(q))


def rotvec_to_quat_torch(rotvec: torch.Tensor) -> torch.Tensor:
    return _wxyz(roma.rotvec_to_unitquat(rotvec))


def quat_to_euler_torch(q: torch.Tensor, order: str = 'xyz', degrees: bool = False) -> torch.Tensor:
    """Unit quaternion to Euler angles.

    order='xyz': (roll, pitch, yaw), extrinsic rotations about x then y then z.
    order='zyx': (yaw, pitch, roll), the same rotation written as intrinsic Z-Y'-X''.
    """
    conventions = {'xyz': 'xyz', 'zyx': 'ZYX'}
    if order not in conventions:
        raise ValueError(f"Unsupported order: {order}")
    return roma.unitquat_to_euler(conventions[order], _xyzw(q), degrees=degrees)


def quat_to_R_torch(q: torch.Tensor, scalar_first: bool = True) -> torch.Tensor:
    """Unit quaternion to rotation matrix (3, 3) / (N, 3, 3)."""
    return roma.unitquat_to_rotmat(_xyzw(q) if scalar_first else q)
