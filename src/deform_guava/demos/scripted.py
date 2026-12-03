"""Cartesian scripted motions on a GenesisRoboEnv (used for demos and tests)."""
from __future__ import annotations

import numpy as np

from deform_guava.sim import franka as F


class Scripted:
    def __init__(self, env, on_step=None):
        self.env = env
        self.on_step = on_step
        T = F.eef_pose_base(env.scene.q)
        self.pos = T[:3, 3] + F.BASE_POS
        self.R = T[:3, :3]
        self.grip = env._gripper_fraction

    def _step(self, q):
        self.env._current_joints = q
        self.env._gripper_fraction = self.grip
        self.env.step(self.env.build_action(q))
        if self.on_step is not None:
            self.on_step()

    def move(self, pos_world, R=None, steps=20, hold=0):
        """Straight-line move of the eef (world position, base-frame rotation) over `steps` control steps."""
        p0, R0 = self.pos.copy(), self.R.copy()
        p1 = np.asarray(pos_world, float)
        R1 = R0 if R is None else np.asarray(R, float)
        steps = max(steps, int(np.ceil(np.linalg.norm(p1 - p0) / 0.02)))
        q = self.env.scene.q[:7].copy()
        for k in range(1, steps + 1):
            a = k / steps
            Ra = _slerp(R0, R1, a)
            q = F.ik(p0 + a * (p1 - p0) - F.BASE_POS, Ra, q, iters=60)
            self._step(q)
        for _ in range(hold):
            self._step(q)
        self.pos, self.R = p1, R1

    def rotate(self, angle_deg, axis="y", steps=20, hold=0):
        v = {"x": 0, "y": 1, "z": 2}[axis]
        ax = np.zeros(3)
        ax[v] = 1.0
        self.move(self.pos, self.R @ _axis_angle(ax, np.deg2rad(angle_deg)), steps, hold)

    def gripper(self, frac, steps=10):
        sc = self.env.scene
        if frac < self.grip:
            steps = max(steps, int(np.ceil((self.grip - frac) * F.FINGER_MAX / (sc.CLOSE_SPEED * sc.CONTROL_DT))) + 2)
        self.grip = frac
        q = self.env.scene.q[:7].copy()
        for _ in range(steps):
            self._step(q)

    def wait(self, steps):
        q = self.env.scene.q[:7].copy()
        for _ in range(steps):
            self._step(q)


def _axis_angle(axis, ang):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def _slerp(R0, R1, a):
    E = R0.T @ R1
    v = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    n = np.linalg.norm(v)
    ang = np.arctan2(n, 0.5 * (np.trace(E) - 1.0))
    if n < 1e-12:
        return R1.copy() if ang < 1.0 else R0.copy()
    return R0 @ _axis_angle(v / n, a * ang)
