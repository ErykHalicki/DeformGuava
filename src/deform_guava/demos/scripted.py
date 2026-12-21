"""Cartesian scripted motions on a GenesisRoboEnv (used for demos and tests).

Each arm of the env's rig keeps its own eef target (world position and rotation), gripper fraction and grasp yaw.
``move``, ``rotate``, ``gripper`` and ``home`` drive one arm, the active one (``use``, the first to begin with) by
default, while the others hold; ``move_arms`` and ``grippers`` take ``{arm: target}`` and drive several arms in the
same control steps. Arms are named by index or by the rig's arm name. ``arm``, ``pos``, ``R``, ``grip`` and ``yaw``
are the active arm's. A step whose joints would turn faster than the arms' joint speed limit is split into as many
control steps as the limit needs, so the arms follow every move as planned and never lag their commands.
"""
from __future__ import annotations

import numpy as np

from deform_guava.sim.kinematics import MAX_JUMP, rotation_error
from deform_guava.sim.scene import GenesisScene

STEP_TURN = 0.98 * GenesisScene.JOINT_SPEED * GenesisScene.CONTROL_DT


class Scripted:
    def __init__(self, env, on_step=None):
        self.env = env
        self.on_step = on_step
        self.arms = env.scene.arms
        poses = [a.eef_world() for a in self.arms]
        self.poss = [T[:3, 3].copy() for T in poses]
        self.Rs = [T[:3, :3].copy() for T in poses]
        self.grips = [float(g) for g in np.atleast_1d(env._gripper_fraction)]
        self.yaws: list[float | None] = [None] * len(self.arms)
        self.qs = [a.q[:a.n].copy() for a in self.arms]
        self.active = 0

    pos = property(lambda self: self.poss[self.active], lambda self, v: self.poss.__setitem__(self.active, v))
    R = property(lambda self: self.Rs[self.active], lambda self, v: self.Rs.__setitem__(self.active, v))
    grip = property(lambda self: self.grips[self.active], lambda self, v: self.grips.__setitem__(self.active, v))
    yaw = property(lambda self: self.yaws[self.active], lambda self, v: self.yaws.__setitem__(self.active, v))
    arm = property(lambda self: self.arms[self.active])

    def index(self, arm: int | str | None) -> int:
        return self.active if arm is None else self.env.rig.arm_index(arm)

    def use(self, arm: int | str):
        """Make ``arm`` the one the single-arm calls drive."""
        self.active = self.index(arm)
        return self.arm

    def _joints(self) -> list[np.ndarray]:
        return [q.copy() for q in self.qs]

    def _drive(self, q: list[np.ndarray]):
        """Command the joints ``q``, over as many control steps as the joint speed limit needs (``STEP_TURN``)."""
        q0 = self.qs
        n = max(1, int(np.ceil(max(float(np.max(np.abs(b - a))) for a, b in zip(q0, q)) / STEP_TURN)))
        for m in range(1, n + 1):
            self._step([a + (b - a) * m / n for a, b in zip(q0, q)])

    def _step(self, q: list[np.ndarray]):
        self.qs = [qi.copy() for qi in q]
        q = np.concatenate(q)
        self.env._current_joints = q
        self.env._gripper_fraction = self.grips[0] if len(self.grips) == 1 else np.array(self.grips)
        self.env.step(self.env.build_action(q))
        if self.on_step is not None:
            self.on_step()

    def move_arms(self, targets: dict, steps=20, hold=0):
        """Straight-line eef moves of several arms over the same `steps` control steps. `targets` maps an arm to a
        world position or a (position, rotation) pair; a rotation of None keeps the arm's current one. A move takes at
        least a step per 2 cm and enough steps that the eef turns well under ``kinematics.MAX_JUMP`` per step. An arm
        holds its joints through every step whose pose it cannot reach (``Arm.reach``), so it never swings towards a
        pose out of reach; if it ends short of the target, its target becomes the pose it holds."""
        plan = {}
        for arm, target in targets.items():
            i = self.index(arm)
            p1, R1 = target if isinstance(target, tuple) else (target, None)
            p1 = np.asarray(p1, float)
            R1 = self.Rs[i] if R1 is None else np.asarray(R1, float)
            plan[i] = (self.poss[i].copy(), self.Rs[i].copy(), p1, R1)
            steps = move_steps(self.poss[i], self.Rs[i], p1, R1, steps)
        q = self._joints()
        short = set()
        for k in range(1, steps + 1):
            a = k / steps
            short.clear()
            for i, (p0, R0, p1, R1) in plan.items():
                qi, ok = self.arms[i].reach(p0 + a * (p1 - p0), _slerp(R0, R1, a), q[i])
                if ok:
                    q[i] = qi
                else:
                    short.add(i)
            self._drive(q)
        for _ in range(hold):
            self._step(q)
        for i, (_, _, p1, R1) in plan.items():
            T = self.arms[i].eef_world(q[i])
            self.poss[i], self.Rs[i] = (T[:3, 3].copy(), T[:3, :3].copy()) if i in short else (p1, R1)
        if short:
            names = ", ".join(self.arms[i].name for i in sorted(short))
            print(f"scripted move: {names} held short of an unreachable target", flush=True)

    def can_move(self, pos_world, R=None, steps=20, arm: int | str | None = None) -> bool:
        """Whether a ``move`` of one arm to the pose would reach every step of the way."""
        i = self.index(arm)
        R1 = self.Rs[i] if R is None else np.asarray(R, float)
        return walk(self.arms[i], self._joints()[i], self.poss[i], self.Rs[i], np.asarray(pos_world, float), R1,
                    steps)[1] == 1.0

    def move(self, pos_world, R=None, steps=20, hold=0, arm: int | str | None = None):
        """Straight-line move of one arm's eef (world position and rotation) over `steps` control steps."""
        self.move_arms({arm: (pos_world, R)}, steps, hold)

    def rotate(self, angle_deg, axis="y", steps=20, hold=0, arm: int | str | None = None):
        i = self.index(arm)
        v = {"x": 0, "y": 1, "z": 2}[axis]
        ax = np.zeros(3)
        ax[v] = 1.0
        self.move(self.poss[i], self.Rs[i] @ _axis_angle(ax, np.deg2rad(angle_deg)), steps, hold, i)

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

    def gripper(self, frac, steps=10, arm: int | str | None = None):
        self.grippers({self.index(arm): frac}, steps)

    def home(self, steps=30, arm: int | str | None = None):
        """Take an arm back to its home joints (out of the other arms' way), unless it is there already: straight up
        to the home pose's height, then along a straight line in joint space."""
        i = self.index(arm)
        a = self.arms[i]
        q1 = a.spec.home_joints()
        if np.max(np.abs(q1 - self._joints()[i])) < 0.05:
            return
        z = a.eef_world(q1)[2, 3]
        if self.poss[i][2] < z:
            self.move([*self.poss[i][:2], z], steps=12, arm=i)
        q = self._joints()
        q0 = q[i].copy()
        for k in range(1, steps + 1):
            q[i] = q0 + (q1 - q0) * k / steps
            self._drive(q)
        T = a.eef_world(q1)
        self.poss[i], self.Rs[i], self.yaws[i] = T[:3, 3].copy(), T[:3, :3].copy(), None

    def wait(self, steps):
        q = self._joints()
        for _ in range(steps):
            self._step(q)


def _axis_angle(axis, ang):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def move_steps(p0, R0, p1, R1, steps=1) -> int:
    """Control steps of a straight-line eef move: at least ``steps``, a step per 2 cm and enough that the eef turns
    well under ``kinematics.MAX_JUMP`` per step."""
    return max(steps, int(np.ceil(np.linalg.norm(p1 - p0) / 0.02)),
               int(np.ceil(np.linalg.norm(rotation_error(R0, R1)) / (0.7 * MAX_JUMP))))


def walk(arm, q, p0, R0, p1, R1, steps=1):
    """Step the joints ``q`` of ``arm`` along a straight-line eef move from (p0, R0) to (p1, R1) as ``Scripted.move``
    steps it: the joints at the first pose out of reach (or the end) and the fraction of the move done by then."""
    n = move_steps(p0, R0, p1, R1, steps)
    for k in range(1, n + 1):
        qk, ok = arm.reach(p0 + k / n * (p1 - p0), _slerp(R0, R1, k / n), q)
        if not ok:
            return q, (k - 1) / n
        q = qk
    return q, 1.0


def _slerp(R0, R1, a):
    E = R0.T @ R1
    v = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    n = np.linalg.norm(v)
    ang = np.arctan2(n, 0.5 * (np.trace(E) - 1.0))
    if n < 1e-12:
        return R1.copy() if ang < 1.0 else R0.copy()
    return R0 @ _axis_angle(v / n, a * ang)
