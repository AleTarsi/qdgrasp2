"""qdgrasp2.quaternions, checked against properties of rotations and hand-built quaternions, for the shapes the
scripts use: single (4,) and batched (N, 4) WXYZ quaternions. roma is only used to draw random quaternions."""
import math

import pytest
import roma
import torch

from qdgrasp2 import quaternions as qt

N = 1000
ATOL = {torch.float32: 1e-5, torch.float64: 1e-12}
DTYPES = [torch.float32, torch.float64]


def random_quats(n, dtype):
    """Random unit WXYZ quaternions, with both signs of w."""
    return roma.quat_xyzw_to_wxyz(roma.random_unitquat((n,), dtype=dtype))


def axis_angle_quat(axis, angle, dtype):
    """WXYZ quaternion of a rotation by angle about axis, built by hand."""
    axis = torch.as_tensor(axis, dtype=dtype)
    axis = axis / axis.norm()
    return torch.cat((torch.tensor([math.cos(angle / 2)], dtype=dtype), math.sin(angle / 2) * axis))


def identity(n, dtype):
    return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype).repeat(n, 1)


def same_rotation(q1, q2, dtype):
    """q and -q are the same rotation."""
    sign = torch.sign((q1 * q2).sum(-1, keepdim=True))
    close(q1, sign * q2, dtype)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def close(a, b, dtype):
    torch.testing.assert_close(a, b, atol=ATOL[dtype], rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
class TestRotations:
    def test_known_rotation(self, dtype):
        """90 deg about z maps x to y, and y to -x."""
        q = axis_angle_quat([0, 0, 1], math.pi / 2, dtype)
        close(qt.quat_rotate_torch(q, torch.tensor([1.0, 0, 0], dtype=dtype)), torch.tensor([0.0, 1, 0], dtype=dtype), dtype)
        close(qt.quat_rotate_torch(q, torch.tensor([0.0, 1, 0], dtype=dtype)), torch.tensor([-1.0, 0, 0], dtype=dtype), dtype)

    def test_conjugate(self, dtype):
        q = random_quats(N, dtype)
        c = qt.quat_conjugate_torch(q)
        close(c, torch.cat((q[:, :1], -q[:, 1:]), dim=1), dtype)
        close(qt.quat_mult_torch(q, c), identity(N, dtype), dtype)
        close(qt.quat_conjugate_torch(q[0]), c[0], dtype)

    def test_rotate_keeps_length_and_inverts(self, dtype):
        q, v = random_quats(N, dtype), torch.randn(N, 3, dtype=dtype)
        r = qt.quat_rotate_torch(q, v)
        close(r.norm(dim=1), v.norm(dim=1), dtype)
        close(qt.quat_rotate_torch(qt.quat_conjugate_torch(q), r), v, dtype)

    def test_mult_composes_rotations(self, dtype):
        """(q1 * q2) applied to v is q2 then q1."""
        q1, q2, v = random_quats(N, dtype), random_quats(N, dtype), torch.randn(N, 3, dtype=dtype)
        close(qt.quat_rotate_torch(qt.quat_mult_torch(q1, q2), v),
              qt.quat_rotate_torch(q1, qt.quat_rotate_torch(q2, v)), dtype)

    def test_mult_known_value(self, dtype):
        """Two quarter turns about z make a half turn about z."""
        q = axis_angle_quat([0, 0, 1], math.pi / 2, dtype)
        same_rotation(qt.quat_mult_torch(q, q), axis_angle_quat([0, 0, 1], math.pi, dtype), dtype)

    def test_shapes(self, dtype):
        """Batch x single broadcasts; single x single or (1, k) gives a single result."""
        qs, q, v = random_quats(N, dtype), random_quats(1, dtype)[0], torch.randn(3, dtype=dtype)
        assert qt.quat_mult_torch(qs, q).shape == (N, 4)
        close(qt.quat_mult_torch(qs, q), qt.quat_mult_torch(qs, q.repeat(N, 1)), dtype)
        assert qt.quat_rotate_torch(qs, v).shape == (N, 3)
        close(qt.quat_rotate_torch(qs, v), qt.quat_rotate_torch(qs, v.repeat(N, 1)), dtype)
        assert qt.quat_mult_torch(q, q[None]).shape == (4,)
        assert qt.quat_rotate_torch(q, v[None]).shape == (3,)
        close(qt.quat_rotate_torch(q, v), qt.quat_rotate_torch(q[None], v[None])[0], dtype)

    def test_batch_mult_is_all_pairs(self, dtype):
        q1, q2 = random_quats(50, dtype), random_quats(30, dtype)
        out = qt.batch_quat_mult_torch(q1, q2)
        assert out.shape == (50, 30, 4)
        for i in (0, 17, 49):
            close(out[i], qt.quat_mult_torch(q1[i], q2), dtype)

    def test_rotvec_to_quat(self, dtype):
        rotvec = torch.randn(N, 3, dtype=dtype)
        rotvec = rotvec / rotvec.norm(dim=1, keepdim=True) * torch.rand(N, 1, dtype=dtype) * math.pi
        q = qt.rotvec_to_quat_torch(rotvec)
        angle = rotvec.norm(dim=1)
        close(q[:, 0], torch.cos(angle / 2), dtype)
        # The rotation axis is left unchanged
        close(qt.quat_rotate_torch(q, rotvec), rotvec, dtype)
        # Single vector, and zero gives the identity
        close(qt.rotvec_to_quat_torch(rotvec[0]), q[0], dtype)
        close(qt.rotvec_to_quat_torch(torch.zeros(3, dtype=dtype)), identity(1, dtype)[0], dtype)

    def test_rotvec_round_trip(self, dtype):
        """Angles below pi come back unchanged, including the small mutation noise (std 0.025) and zero."""
        rotvec = torch.randn(N, 3, dtype=dtype)
        rotvec = rotvec / rotvec.norm(dim=1, keepdim=True) * torch.rand(N, 1, dtype=dtype) * 3.0
        small = torch.normal(0.0, 0.025, size=(N, 3), dtype=dtype)
        small[0] = 0
        for r in (rotvec, small):
            atol = 1e-4 if dtype == torch.float32 else ATOL[dtype]
            torch.testing.assert_close(qt.quat_to_rotvec_torch(qt.rotvec_to_quat_torch(r)), r, atol=atol, rtol=0)

    def test_quat_to_rotvec_ignores_sign(self, dtype):
        """q and -q give the same rotation vector, with angle in [0, pi]."""
        q = random_quats(N, dtype)
        r = qt.quat_to_rotvec_torch(q)
        assert (r.norm(dim=1) <= math.pi + 1e-6).all()
        atol = 1e-4 if dtype == torch.float32 else ATOL[dtype]
        torch.testing.assert_close(qt.quat_to_rotvec_torch(-q), r, atol=atol, rtol=0)

    def test_euler(self, dtype):
        """xyz = extrinsic roll about x, then pitch about y, then yaw about z: q = q_z * q_y * q_x.
        zyx gives the same angles in reverse order."""
        n = 200
        roll = (torch.rand(n, dtype=dtype) * 2 - 1) * 3.0
        pitch = (torch.rand(n, dtype=dtype) * 2 - 1) * 1.4  # away from gimbal lock at +-pi/2
        yaw = (torch.rand(n, dtype=dtype) * 2 - 1) * 3.0
        q = torch.stack([
            qt.quat_mult_torch(axis_angle_quat([0, 0, 1], float(c), dtype),
                               qt.quat_mult_torch(axis_angle_quat([0, 1, 0], float(b), dtype),
                                                  axis_angle_quat([1, 0, 0], float(a), dtype)))
            for a, b, c in zip(roll, pitch, yaw)])
        expected = torch.stack((roll, pitch, yaw), dim=1)
        atol = 1e-4 if dtype == torch.float32 else 1e-10
        torch.testing.assert_close(qt.quat_to_euler_torch(q, "xyz"), expected, atol=atol, rtol=0)
        torch.testing.assert_close(qt.quat_to_euler_torch(q, "zyx"), expected.flip(1), atol=atol, rtol=0)
        torch.testing.assert_close(qt.quat_to_euler_torch(q[0], "xyz"), expected[0], atol=atol, rtol=0)
        with pytest.raises(ValueError):
            qt.quat_to_euler_torch(q, "yxz")

    def test_rotation_matrix(self, dtype):
        q, v = random_quats(N, dtype), torch.randn(N, 3, dtype=dtype)
        R = qt.quat_to_R_torch(q)
        assert R.shape == (N, 3, 3) and R.dtype == dtype
        close(R @ R.transpose(1, 2), torch.eye(3, dtype=dtype).expand(N, 3, 3), dtype)
        close(torch.linalg.det(R), torch.ones(N, dtype=dtype), dtype)
        close((R @ v[:, :, None])[:, :, 0], qt.quat_rotate_torch(q, v), dtype)
        # scalar_first=False takes XYZW input
        close(qt.quat_to_R_torch(roma.quat_wxyz_to_xyzw(q), scalar_first=False), R, dtype)
        close(qt.quat_to_R_torch(q[0]), R[0], dtype)


class TestMixedDtypes:
    """Operands with different dtypes are rejected, not cast: the conversion belongs where the data enters torch
    (e.g. a float64 quaternion read from the config, see EvaluationSimulation.randomize_obj_pose)."""

    @pytest.mark.parametrize("fn, a, b", [
        ("quat_mult_torch", (N, 4, torch.float32), (4, torch.float64)),
        ("quat_mult_torch", (N, 4, torch.float64), (N, 4, torch.float32)),
        ("quat_rotate_torch", (N, 4, torch.float32), (N, 3, torch.float64)),
        ("batch_quat_mult_torch", (7, 4, torch.float32), (5, 4, torch.float64)),
    ])
    def test_mixed_dtypes_raise(self, fn, a, b):
        x = torch.randn(*a[:-1], dtype=a[-1])
        y = torch.randn(*b[:-1], dtype=b[-1])
        with pytest.raises(TypeError, match=fn):
            getattr(qt, fn)(x, y)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_same_dtype_kept(self, dtype):
        q1, q2 = random_quats(N, dtype), random_quats(N, dtype)
        assert qt.quat_mult_torch(q1, q2).dtype == dtype
        assert qt.quat_rotate_torch(q1, torch.randn(N, 3, dtype=dtype)).dtype == dtype
