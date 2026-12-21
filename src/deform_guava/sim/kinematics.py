"""Forward and inverse kinematics of one serial chain, read straight off a URDF, and the rotation helpers it uses.

Pure numpy and scipy, no simulator: anything that plans in Cartesian space (the scripted demos, the tasks' start
poses) computes joint targets the same way whether the arm is simulated or real. Joint values are radians and
quaternions are (w, x, y, z). ``MAX_JUMP`` (rad) is the most any joint may change between two consecutive solutions of
a tracked path, which are ~1-2 cm and a few degrees apart: a larger change is a jump to another configuration of the
arm (e.g. a wrist flip) that the arm would swing through, so planners treat that pose as out of reach.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

MAX_JUMP = 0.3


def rpy_matrix(roll, pitch, yaw):
    """Rz(yaw) @ Ry(pitch) @ Rx(roll), the URDF convention."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_rpy(rot):
    """Inverse of rpy_matrix. At pitch +-90 deg roll is folded into yaw."""
    sp = -rot[2, 0]
    pitch = np.arcsin(np.clip(sp, -1.0, 1.0))
    if abs(sp) > 1 - 1e-9:
        return np.array([0.0, pitch, np.arctan2(-rot[0, 1], rot[1, 1])])
    return np.array([np.arctan2(rot[2, 1], rot[2, 2]), pitch, np.arctan2(rot[1, 0], rot[0, 0])])


def axis_angle(axis, angle):
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    c, s, t = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def transform(rotation=np.eye(3), translation=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, translation
    return T


def rotation_error(rot, target):
    """Rotation vector taking ``rot`` to ``target``."""
    dr = target @ rot.T
    angle = np.arccos(np.clip((np.trace(dr) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    return angle / (2 * np.sin(angle)) * np.array([dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]])


def wxyz_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_wxyz(m) -> np.ndarray:
    """Unit quaternion of a rotation matrix, with w >= 0."""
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


@cache
def _joints_by_child(urdf: str) -> dict:
    """child link -> its joint element, for the whole URDF."""
    return {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}


def _floats(el, attr, default="0 0 0"):
    return [float(v) for v in (el.get(attr, default) if el is not None else default).split()]


class Chain:
    """The serial chain of a URDF from ``base_link`` (the URDF's root by default) to ``tool_link``, followed by the
    fixed ``tool`` transform. ``joint_names``, ``lower`` and ``upper`` are its moving joints and their limits, base
    to tool."""

    def __init__(self, urdf, tool_link: str, base_link: str | None = None, tool=None):
        self.urdf = Path(urdf)
        self.tool_link = tool_link
        self.tool = np.eye(4) if tool is None else np.asarray(tool, dtype=float)
        by_child = _joints_by_child(str(self.urdf))
        chain, link = [], tool_link
        while link in by_child and link != base_link:
            j = by_child[link]
            o = j.find("origin")
            moving = j.get("type") != "fixed"
            limit = j.find("limit")
            chain.append((transform(rpy_matrix(*_floats(o, "rpy")), _floats(o, "xyz")),
                          np.array(_floats(j.find("axis"), "xyz", "1 0 0")) if moving else None,
                          (float(limit.get("lower")), float(limit.get("upper"))) if moving else None,
                          j.get("name") if moving else None))
            link = j.find("parent").get("link")
        if base_link is not None and link != base_link:
            raise ValueError(f"{self.urdf.name}: {base_link} is not an ancestor of {tool_link}")
        self.base_link = link
        self._chain = chain[::-1]
        self.joint_names = [name for *_, name in self._chain if name is not None]
        self.n = len(self.joint_names)
        limits = np.array([lim for _, axis, lim, _ in self._chain if axis is not None], dtype=float).reshape(-1, 2)
        self.lower, self.upper = limits[:, 0], limits[:, 1]

    def _forward(self, q):
        """Tool pose and the world axis and origin of each moving joint."""
        T, q, axes, origins = np.eye(4), iter(np.asarray(q, dtype=float)[:self.n]), [], []
        for origin, axis, _, _ in self._chain:
            T = T @ origin
            if axis is not None:
                axes.append(T[:3, :3] @ axis)
                origins.append(T[:3, 3])
                T = T @ transform(axis_angle(axis, next(q)))
        return T @ self.tool, np.array(axes).reshape(-1, 3), np.array(origins).reshape(-1, 3)

    def forward(self, q) -> np.ndarray:
        """4x4 pose of the tool frame for joints ``q`` (n,), in the base link frame."""
        return self._forward(q)[0]

    def jacobian(self, q) -> np.ndarray:
        """6 x n geometric Jacobian of the tool frame (linear rows first), in the base link frame."""
        T, axes, origins = self._forward(q)
        return np.vstack([np.cross(axes, T[:3, 3] - origins).T, axes.T])

    def closest(self, pos, rot, seed, iters=200, tol=1e-4, restarts=16, rot_weight=0.1):
        """The joints within the URDF's limits that bring the tool closest to ``pos`` with orientation ``rot`` (3x3):
        (joints, position error in m, orientation error in rad), which is the closest it gets when the pose is out of
        reach.

        Bounded nonlinear least squares (scipy's dogbox, on the geometric Jacobian) from ``seed``, so a solution stays
        near the seed when one is there. If that misses by more than ``tol`` (m, and 10 * tol rad), it tries again
        from ``restarts`` seeds drawn uniformly within the limits (a fixed stream, so the same call gives the same
        answer) and keeps the closest. The orientation error counts ``rot_weight`` metres per radian (0.1: 1 deg ~
        1.7 mm). ``iters`` caps the evaluations of each solve."""
        lo, hi = self.lower, self.upper
        pos, rot = np.asarray(pos, dtype=float), np.asarray(rot, dtype=float)

        scale = np.array([-1.0] * 3 + [-rot_weight] * 3)[:, None]

        def errors(q):
            T = self.forward(q)
            return pos - T[:3, 3], rotation_error(T[:3, :3], rot)

        def residual(q):
            dp, dr = errors(q)
            return np.concatenate([dp, rot_weight * dr])

        def jac(q):
            return scale * self.jacobian(q)

        def solve(q):
            q = least_squares(residual, np.clip(q, lo, hi), jac=jac, bounds=(lo, hi), method="dogbox",
                              max_nfev=iters).x
            dp, dr = errors(q)
            return q, float(np.linalg.norm(dp)), float(np.linalg.norm(dr))

        best = solve(np.asarray(seed, dtype=float)[:self.n])
        rng = np.random.default_rng(0)
        for _ in range(restarts):
            if best[1] < tol and best[2] < 10 * tol:
                break
            q, m, r = solve(rng.uniform(lo, hi))
            if m + rot_weight * r < best[1] + rot_weight * best[2]:
                best = (q, m, r)
        return best

    def inverse(self, pos, rot, seed, iters=200, tol=1e-4, restarts=16):
        """Joints within the URDF's limits putting the tool at ``pos`` with orientation ``rot`` (3x3), by ``closest``.
        Raises ValueError if it does not converge within ``tol`` (m, and 10 * tol rad)."""
        q, pos_err, rot_err = self.closest(pos, rot, seed, iters, tol, restarts)
        if pos_err < tol and rot_err < 10 * tol:
            return q
        raise ValueError(f"IK did not converge to {np.round(np.asarray(pos, dtype=float), 4).tolist()} "
                         f"(residual {pos_err:.4f} m, {np.degrees(rot_err):.1f} deg)")
