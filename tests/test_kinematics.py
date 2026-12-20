"""Kinematics of both arms without a simulator: URDF limits, Jacobian, IK round trips and the top-down grasp frame."""
import numpy as np

from deform_guava.sim.franka import FRANKA_ARM
from deform_guava.sim.kinematics import axis_angle, mat_to_wxyz, matrix_rpy, rotation_error, rpy_matrix, wxyz_to_mat
from deform_guava.sim.yam import YAM_ARM

ARMS = (FRANKA_ARM, YAM_ARM)


def configs(arm, n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(arm.lower + 0.05, arm.upper - 0.05, size=(n, arm.n))


def test_urdf_limits():
    assert FRANKA_ARM.chain.joint_names == [f"panda_joint{i}" for i in range(1, 8)]
    np.testing.assert_allclose(FRANKA_ARM.lower, [-2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671])
    np.testing.assert_allclose(FRANKA_ARM.upper, [2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671])
    assert YAM_ARM.chain.joint_names == [f"joint{i}" for i in range(1, 7)]
    np.testing.assert_allclose(YAM_ARM.lower, [-2.61799, 0.0, 0.0, -1.69297, -1.5708, -2.0944])
    np.testing.assert_allclose(YAM_ARM.upper, [3.14159, 3.66519, 3.14159, 1.5708, 1.5708, 2.0944])
    for arm in ARMS:
        assert np.all(arm.lower <= arm.home) and np.all(arm.home <= arm.upper)


def test_rotation_helpers():
    rng = np.random.default_rng(0)
    for _ in range(50):
        rpy = rng.uniform(-np.pi, np.pi, 3) * [1, 0.49, 1]
        R = rpy_matrix(*rpy)
        np.testing.assert_allclose(rpy_matrix(*matrix_rpy(R)), R, atol=1e-9)
        np.testing.assert_allclose(wxyz_to_mat(mat_to_wxyz(R)), R, atol=1e-9)
        axis, angle = rng.normal(size=3), rng.uniform(0, 3)
        expected = axis / np.linalg.norm(axis) * angle
        np.testing.assert_allclose(rotation_error(np.eye(3), axis_angle(axis, angle)), expected, atol=1e-9)


def test_jacobian():
    for arm in ARMS:
        for q in configs(arm, 5):
            T, J, h = arm.chain.forward(q), arm.chain.jacobian(q), 1e-6
            for i in range(arm.n):
                dq = q.copy()
                dq[i] += h
                Ti = arm.chain.forward(dq)
                np.testing.assert_allclose(J[:3, i], (Ti[:3, 3] - T[:3, 3]) / h, atol=1e-5)
                np.testing.assert_allclose(J[3:, i], rotation_error(T[:3, :3], Ti[:3, :3]) / h, atol=1e-5)


def test_ik_round_trip_from_home():
    for arm in ARMS:
        for q in configs(arm, 20, seed=1):
            T = arm.eef_pose(q)
            q2 = arm.chain.inverse(T[:3, 3], T[:3, :3], arm.home)
            assert np.all(q2 >= arm.lower) and np.all(q2 <= arm.upper)
            T2 = arm.eef_pose(q2)
            assert np.linalg.norm(T2[:3, 3] - T[:3, 3]) < 1e-4
            assert np.linalg.norm(rotation_error(T2[:3, :3], T[:3, :3])) < 1e-3


def test_ik_tracking_stays_near_seed():
    rng = np.random.default_rng(2)
    for arm in ARMS:
        for _ in range(20):
            q = np.clip(arm.home + rng.normal(0, 0.3, arm.n), arm.lower, arm.upper)
            T = arm.eef_pose(q)
            q2 = arm.ik(T[:3, 3], T[:3, :3], q + rng.normal(0, 0.02, arm.n), restarts=0)
            assert np.linalg.norm(arm.eef_pose(q2)[:3, 3] - T[:3, 3]) < 1e-3
            assert np.abs(q2 - q).max() < 0.2


def test_ik_out_of_reach_is_closest():
    for arm in ARMS:
        q, pos_err, _ = arm.chain.closest([3.0, 0.0, 0.3], arm.down_rotation(), arm.home)
        assert pos_err > 1.0 and np.all(q >= arm.lower) and np.all(q <= arm.upper)


def test_down_rotation_points_fingers_down():
    for arm in ARMS:
        for yaw in (0.0, 0.7, -2.0):
            R = arm.down_rotation(yaw)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            tcp = R @ arm.tcp_to_eef.T
            np.testing.assert_allclose(tcp[:, 2], [0, 0, -1], atol=1e-12)
            np.testing.assert_allclose(abs(tcp[:, 1] @ [np.cos(yaw), np.sin(yaw), 0]), 1.0, atol=1e-12)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
