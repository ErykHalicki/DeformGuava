from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .. import franka as F
from ..camera import CameraPose
from ..scene import GenesisScene, SimSettings


def result(checks, metrics=None):
    """Same schema as guava.sim.scoring.result (kept local so guava stays optional)."""
    return {'version': 'task-owned-v1', 'success': bool(all(checks.values())),
            'checks': {k: bool(v) for k, v in checks.items()}, 'metrics': metrics or {}}


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def daxbench_reward(dist: float, lam: float = 20.0) -> float:
    """DaXBench ground-truth reward exp(-lambda * D(s, g))."""
    return float(np.exp(-lam * dist))


@dataclass
class InitialRobot:
    q7: np.ndarray
    finger: float = F.FINGER_MAX


class Task:
    """A DaXBench-style deformable task. Subclasses add their objects to the scene and score the result."""

    name = "task"
    daxbench_name = ""
    instruction = ""
    horizon = 100000
    video_camera: CameraPose | None = None
    particles = False

    def sim_settings(self) -> SimSettings:
        return SimSettings()

    def build(self, scene: GenesisScene, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def initial_robot(self, scene: GenesisScene, rng: np.random.Generator) -> InitialRobot:
        return InitialRobot(F.HOME_JOINTS.copy())

    def after_reset(self, scene: GenesisScene) -> None:
        """Hook run once the robot is at its initial pose (attachments, welds)."""

    def distance(self, scene: GenesisScene) -> float:
        raise NotImplementedError

    def score(self, scene: GenesisScene) -> dict:
        raise NotImplementedError

    def reward(self, scene: GenesisScene) -> float:
        return daxbench_reward(self.distance(scene))

    def object_names(self) -> dict[str, str]:
        """Prompt names for the scene's objects (guava object_aliases)."""
        return {}
