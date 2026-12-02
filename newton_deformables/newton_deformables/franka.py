"""Franka FR3 kinematics shared by the Newton scene and the scripted demos.

The world layout copies guava's robosuite tasks: table top at z=0.8, robot base
(``fixed_mount0_base``) at (-0.56, 0, 0.922), facing +x. The end-effector frame is
pybullet's ``panda_grasptarget`` (hand + 0.1034 m) with robosuite's
``gripper0_right_eef`` axis convention, so guava's ``IKPoseSolver`` and
``RobotArm`` work unchanged.
"""
from __future__ import annotations

import numpy as np

BASE_POS = np.array([-0.56, 0.0, 0.922])
TABLE_TOP_Z = 0.8
TABLE_HALF = (0.4, 0.4, 0.025)
FINGER_MAX = 0.04
HAND_TO_TCP = 0.1034
FLANGE = 0.107

HOME_JOINTS = np.array([0.0, -np.pi / 36, 0.0, -np.pi / 2 - np.pi / 3, 0.0, np.pi - 0.49, np.pi / 4])
JOINT_LOWER = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
JOINT_UPPER = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])

_DH = [
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
]

# Rotation from the Panda hand frame to robosuite's eef frame (a -90 deg yaw), fixed by matching
# robosuite's eef quaternion at its home pose.
R_HAND_TO_EEF = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _dh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -d * sa],
        [st * sa, ct * sa, ca, d * ca],
        [0.0, 0.0, 0.0, 1.0],
    ])


def _rotz(t):
    c, s = np.cos(t), np.sin(t)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def hand_pose_base(q: np.ndarray) -> np.ndarray:
    """4x4 pose of the Panda hand frame in the robot base frame."""
    T = np.eye(4)
    for (a, d, alpha), th in zip(_DH, q[:7]):
        T = T @ _dh(a, d, alpha, th)
    F = np.eye(4)
    F[2, 3] = FLANGE
    return T @ F @ _rotz(-np.pi / 4)


def tcp_pose_base(q: np.ndarray) -> np.ndarray:
    """Panda grasp target (between the fingertips) with the hand's axes, base frame."""
    T = hand_pose_base(q)
    O = np.eye(4)
    O[2, 3] = HAND_TO_TCP
    return T @ O


def eef_pose_base(q: np.ndarray) -> np.ndarray:
    """Grasp target with robosuite's eef axes, base frame."""
    T = tcp_pose_base(q)
    T[:3, :3] = T[:3, :3] @ R_HAND_TO_EEF
    return T


def base_to_world() -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = BASE_POS
    return T


def mat_to_wxyz(R: np.ndarray) -> np.ndarray:
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _rot_err(R_target, R):
    E = R_target @ R.T
    angle = np.arccos(np.clip((np.trace(E) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


def ik(pos_base: np.ndarray, R_base: np.ndarray | None, q0: np.ndarray, iters: int = 200,
       rest: np.ndarray | None = None, tol: float = 1e-4) -> np.ndarray:
    """Damped least squares IK for the eef frame (base coordinates)."""
    q = np.array(q0[:7], dtype=np.float64)
    rest = HOME_JOINTS if rest is None else rest
    for _ in range(iters):
        T = eef_pose_base(q)
        e_p = pos_base - T[:3, 3]
        e_r = _rot_err(R_base, T[:3, :3]) if R_base is not None else np.zeros(3)
        err = np.concatenate([e_p, e_r if R_base is not None else []])
        if np.linalg.norm(e_p) < tol and (R_base is None or np.linalg.norm(e_r) < 1e-3):
            break
        J = np.zeros((len(err), 7))
        h = 1e-6
        for j in range(7):
            dq = q.copy()
            dq[j] += h
            Tj = eef_pose_base(dq)
            J[:3, j] = (Tj[:3, 3] - T[:3, 3]) / h
            if R_base is not None:
                J[3:, j] = _rot_err(Tj[:3, :3], T[:3, :3]) / h
        lam = 1e-3
        JJt = J @ J.T + lam * np.eye(len(err))
        dq = J.T @ np.linalg.solve(JJt, err)
        null = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
        dq += 0.05 * null @ (rest - q)
        n = np.linalg.norm(dq)
        if n > 0.2:
            dq *= 0.2 / n
        q = np.clip(q + dq, JOINT_LOWER, JOINT_UPPER)
    return q


def down_rotation(yaw: float = 0.0) -> np.ndarray:
    """eef rotation (base frame) for a top-down grasp, matching guava's align_down quaternion."""
    return wxyz_to_mat(np.array([0.0, np.cos(yaw / 2), np.sin(yaw / 2), 0.0]))
