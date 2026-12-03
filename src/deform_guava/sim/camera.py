"""Named camera poses matching guava's robosuite cameras, rendered with Genesis cameras."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import franka as F


@dataclass(frozen=True)
class CameraPose:
    pos: tuple[float, float, float]
    rot: tuple  # 3x3, columns are camera x (right), y (up), z (backward) in world
    fovy: float = 45.0

    def lookat(self) -> np.ndarray:
        return np.asarray(self.pos) - _orthonormal(self.rot)[:, 2]

    def up(self) -> np.ndarray:
        return _orthonormal(self.rot)[:, 1]


def look_at(eye, target, fovy=45.0) -> CameraPose:
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return CameraPose(tuple(eye), tuple(map(tuple, np.stack([right, up, back], 1))), fovy)


ROBOSUITE_CAMERAS = {
    "frontview": CameraPose((1.6, 0.0, 1.45), ((0.0, -0.2582, 0.9661), (1.0, 0.0, 0.0), (0.0, 0.9661, 0.2582))),
    "agentview": CameraPose((0.5, 0.0, 1.35), ((0.0, -0.7061, 0.7081), (1.0, 0.0, 0.0), (0.0, 0.7081, 0.7061))),
    "birdview": CameraPose((-0.2, 0.0, 3.0), ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
    "sideview": CameraPose((-0.05651775, 1.27612241, 1.48795722),
                           ((-0.9997, -0.0078, 0.0228), (0.0241, -0.3007, 0.9534), (-0.0006, 0.9537, 0.3008))),
}


def intrinsics(width: int, height: int, fovy: float) -> np.ndarray:
    f = 0.5 * height / np.tan(np.deg2rad(fovy) / 2)
    return np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])


def _orthonormal(R):
    u, _, vt = np.linalg.svd(np.asarray(R, float))
    return u @ vt


def pose_cv_base(cam: CameraPose) -> np.ndarray:
    """OpenCV camera -> robot base 4x4 transform (guava's pose_mat)."""
    T = np.eye(4)
    T[:3, :3] = _orthonormal(cam.rot) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = cam.pos
    return np.linalg.inv(F.base_to_world()) @ T
