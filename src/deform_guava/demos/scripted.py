"""Cartesian scripted motions on a GenesisRoboEnv (used for demos and tests).

Each arm of the env's rig keeps its own eef target (world position and rotation) and gripper fraction. ``move``,
``rotate`` and ``gripper`` drive one arm, the first by default, while the others hold; ``move_arms`` and ``grippers``
take ``{arm: target}`` and drive several arms in the same control steps. Arms are named by index or by the rig's arm
name. ``pos``, ``R`` and ``grip`` are the first arm's.
"""
from __future__ import annotations

import numpy as np


class Scripted:
    def __init__(self, env, on_step=None):
        self.env = env
        self.on_step = on_step
        self.arms = env.scene.arms
        poses = [a.eef_world() for a in self.arms]
        self.poss = [T[:3, 3].copy() for T in poses]
        self.Rs = [T[:3, :3].copy() for T in poses]
        self.grips = [float(g) for g in np.atleast_1d(env._gripper_fraction)]

    pos = property(lambda self: self.poss[0], lambda self, v: self.poss.__setitem__(0, v))
    R = property(lambda self: self.Rs[0], lambda self, v: self.Rs.__setitem__(0, v))
    grip = property(lambda self: self.grips[0], lambda self, v: self.grips.__setitem__(0, v))

    def index(self, arm: int | str) -> int:
        return self.env.rig.arm_index(arm)

    def _joints(self) -> list[np.ndarray]:
        return [a.q[:a.n].copy() for a in self.arms]

    def _step(self, q):
        q = np.concatenate(q) if isinstance(q, list) else q
        self.env._current_joints = q
        self.env._gripper_fraction = self.grips[0] if len(self.grips) == 1 else np.array(self.grips)
        self.env.step(self.env.build_action(q))
        if self.on_step is not None:
            self.on_step()

    def move_arms(self, targets: dict, steps=20, hold=0):
        """Straight-line eef moves of several arms over the same `steps` control steps. `targets` maps an arm to a
        world position or a (position, rotation) pair; a rotation of None keeps the arm's current one."""
        plan = {}
        for arm, target in targets.items():
            i = self.index(arm)
            p1, R1 = target if isinstance(target, tuple) else (target, None)
            p1 = np.asarray(p1, float)
            R1 = self.Rs[i] if R1 is None else np.asarray(R1, float)
            plan[i] = (self.poss[i].copy(), self.Rs[i].copy(), p1, R1)
            steps = max(steps, int(np.ceil(np.linalg.norm(p1 - self.poss[i]) / 0.02)))
        q = self._joints()
        for k in range(1, steps + 1):
            a = k / steps
            for i, (p0, R0, p1, R1) in plan.items():
                q[i] = self.arms[i].ik(p0 + a * (p1 - p0), _slerp(R0, R1, a), q[i], iters=60, restarts=0)
            self._step(q)
        for _ in range(hold):
            self._step(q)
        for i, (_, _, p1, R1) in plan.items():
            self.poss[i], self.Rs[i] = p1, R1

    def move(self, pos_world, R=None, steps=20, hold=0, arm: int | str = 0):
        """Straight-line move of one arm's eef (world position and rotation) over `steps` control steps."""
        self.move_arms({arm: (pos_world, R)}, steps, hold)

    def rotate(self, angle_deg, axis="y", steps=20, hold=0, arm: int | str = 0):
        i = self.index(arm)
        v = {"x": 0, "y": 1, "z": 2}[axis]
        ax = np.zeros(3)
        ax[v] = 1.0
        self.move(self.poss[i], self.Rs[i] @ _axis_angle(ax, np.deg2rad(angle_deg)), steps, hold, arm)

    def grippers(self, fracs: dict, steps=10):
        """Set the gripper fraction (1 open, 0 closed) of several arms and step until the slowest has closed."""
        sc = self.env.scene
        for arm, frac in fracs.items():
            i = self.index(arm)
            if frac < self.grips[i]:
                travel = (self.grips[i] - frac) * self.arms[i].model.finger_max
                steps = max(steps, int(np.ceil(travel / (sc.CLOSE_SPEED * sc.CONTROL_DT))) + 2)
            self.grips[i] = frac
        self.wait(steps)

    def gripper(self, frac, steps=10, arm: int | str = 0):
        self.grippers({arm: frac}, steps)

    def wait(self, steps):
        q = self._joints()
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
