from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..scene import GenesisScene, SimSettings


def result(checks, metrics=None):
    """guava's task-owned scorer schema."""
    return {'version': 'task-owned-v1', 'success': bool(all(checks.values())),
            'checks': {k: bool(v) for k, v in checks.items()}, 'metrics': metrics or {}}


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def goal_reward(dist: float, lam: float = 20.0) -> float:
    """Reward exp(-lambda * D(s, g)) from the distance D between the state and the goal."""
    return float(np.exp(-lam * dist))


@dataclass
class InitialRobot:
    q: np.ndarray
    finger: float


class Task:
    """A manipulation task. Subclasses add their objects to the scene and score the result. ``rig`` names the robot
    station (``rig.RIGS``) the task runs on; the scene carries it as ``scene.rig``. ``video_view`` is the camera that
    frames the task, ``(eye, target, fovy)`` in metres from the rig's workspace point on the table top; without one,
    or on another rig than the task's own, the rig's video camera is used."""

    name = "task"
    rig = "franka"
    instruction = ""
    horizon = 100000
    video_view: tuple | None = None
    particles = False

    def sim_settings(self) -> SimSettings:
        return SimSettings()

    def build(self, scene: GenesisScene, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def initial_robot(self, scene: GenesisScene, rng: np.random.Generator) -> InitialRobot | list[InitialRobot]:
        """Initial joints and finger opening: one InitialRobot on a single-arm rig, one per arm otherwise."""
        inits = [InitialRobot(arm.spec.home_joints(), arm.model.finger_max) for arm in scene.arms]
        return inits[0] if len(inits) == 1 else inits

    def after_reset(self, scene: GenesisScene) -> None:
        """Hook run once the robot is at its initial pose (attachments, welds)."""

    def distance(self, scene: GenesisScene) -> float:
        raise NotImplementedError

    def score(self, scene: GenesisScene) -> dict:
        raise NotImplementedError

    def reward(self, scene: GenesisScene) -> float:
        return goal_reward(self.distance(scene))

    def object_names(self) -> dict[str, str]:
        """Prompt names for the scene's objects (guava object_aliases)."""
        return {}
