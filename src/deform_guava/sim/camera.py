"""Named camera poses matching guava's robosuite cameras and cameras mounted on robot links, rendered with Genesis
cameras."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraPose:
    pos: tuple[float, float, float]
    rot: tuple  # 3x3, columns are camera x (right), y (up), z (backward) in world
    fovy: float = 45.0
    size: tuple[int, int] | None = None

    def lookat(self) -> np.ndarray:
        return np.asarray(self.pos) - _orthonormal(self.rot)[:, 2]

    def up(self) -> np.ndarray:
        return _orthonormal(self.rot)[:, 1]


@dataclass(frozen=True)
class MountedCamera:
    """A camera fixed to a robot link: `pos` and `rot` are a CameraPose's, in the link frame. `robot` names the arm
    that carries the link on a robot with several; `size` (width, height) defaults to the main view's."""
    link: str
    pos: tuple[float, float, float]
    rot: tuple
    fovy: float = 60.0
    size: tuple[int, int] | None = None
    near: float = 0.01
    robot: str | None = None

    def offset(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = _orthonormal(self.rot)
        T[:3, 3] = self.pos
        return T

    def at(self, link_T: np.ndarray) -> CameraPose:
        """The camera's world pose when its link is at the 4x4 world pose `link_T`."""
        T = np.asarray(link_T, float) @ self.offset()
        return CameraPose(tuple(T[:3, 3]), tuple(map(tuple, T[:3, :3])), self.fovy, self.size)


def look_at(eye, target, fovy=45.0, up=(0.0, 0.0, 1.0), size: tuple[int, int] | None = None) -> CameraPose:
    """A camera at `eye` looking at `target`; `size` (width, height) defaults to the main view's."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return CameraPose(tuple(eye), tuple(map(tuple, np.stack([right, up, back], 1))), fovy, size)


def mounted(link: str, eye, target, up, **kw) -> MountedCamera:
    """A camera on `link` at `eye` looking at `target` with `up` towards the top of the image, all in the link frame."""
    p = look_at(eye, target, up=up)
    return MountedCamera(link, p.pos, p.rot, **kw)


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


def pose_cv_world(cam: CameraPose) -> np.ndarray:
    """OpenCV camera -> world 4x4 transform."""
    T = np.eye(4)
    T[:3, :3] = _orthonormal(cam.rot) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = cam.pos
    return T


def pose_cv_base(cam: CameraPose, base_to_world: np.ndarray) -> np.ndarray:
    """OpenCV camera -> robot base 4x4 transform (guava's pose_mat), for the base at ``base_to_world``. A mounted
    camera is given at its current pose (``MountedCamera.at``)."""
    return np.linalg.inv(base_to_world) @ pose_cv_world(cam)


def camera_sizes(cameras: dict, cam_size, video_size: int | None = None) -> dict[str, tuple[int, int]]:
    """(width, height) of every Genesis camera the named cameras need: each one, plus its square ``<name>/video``
    twin when `video_size` is set."""
    sizes = {name: tuple(getattr(cam, "size", None) or cam_size) for name, cam in cameras.items()}
    if video_size is not None:
        sizes.update({f"{name}/video": (video_size, video_size) for name in cameras})
    return sizes


def genesis_camera(cam: CameraPose | MountedCamera, res) -> dict:
    """``Scene.add_camera`` arguments. A mounted camera gets its pose when it is attached to its link after the
    build."""
    if isinstance(cam, MountedCamera):
        return dict(res=res, fov=cam.fovy, near=cam.near, GUI=False)
    return dict(res=res, pos=tuple(cam.pos), lookat=tuple(cam.lookat()), up=tuple(cam.up()), fov=cam.fovy, GUI=False)
