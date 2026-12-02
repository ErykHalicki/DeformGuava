"""Raytraced RGB-D cameras matching guava's robosuite camera names and intrinsics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp
from scipy.spatial import cKDTree

from newton.sensors import SensorCamera

from . import franka as F

PARTICLE_HIT = 0xFFFFFFFE
NO_HIT = 0xFFFFFFFF


@dataclass(frozen=True)
class CameraPose:
    pos: tuple[float, float, float]
    rot: tuple  # 3x3, columns are camera x (right), y (up), z (backward) in world
    fovy: float = 45.0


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


class RGBDCamera:
    """Renders RGB, planar depth [m], K and the OpenCV camera pose for a DeformableScene."""

    def __init__(self, scene, width=512, height=512, background=(0.86, 0.88, 0.92)):
        self.scene = scene
        self.width, self.height = width, height
        m = scene.model
        dev = scene.device
        clear = SensorCamera.ClearData(clear_color=self._pack(background), clear_depth=-1.0)
        self.sensor = SensorCamera(m, default_clear_data=clear)
        self.sensor.create_default_light(enable_shadows=True)
        cfg = self.sensor.default_render_config
        cfg.enable_shadows = True
        self.color = self.sensor.allocate_image_color(1, width, height)
        self.depth = self.sensor.allocate_image_depth(1, width, height)
        self.fdepth = self.sensor.allocate_image_depth_forward(1, width, height)
        self.index = self.sensor.allocate_image_shape_index(1, width, height)
        self._rays = {}
        self.render_radius = wp.array(m.particle_radius.numpy() * scene.render_scale, dtype=float, device=dev)
        self.particle_color = np.asarray(scene.particle_color, np.float32)

    @staticmethod
    def _pack(rgb):
        r, g, b = (int(255 * c) for c in rgb)
        return r | (g << 8) | (b << 16) | (255 << 24)

    def _rays_for(self, fovy):
        if fovy not in self._rays:
            K = intrinsics(self.width, self.height, fovy)
            self._rays[fovy] = SensorCamera.compute_camera_rays_pinhole_opencv(
                self.width, self.height, K[0, 0], K[1, 1], K[0, 2], K[1, 2], device=self.scene.device)
        return self._rays[fovy]

    def render(self, cam: CameraPose, depth: bool = False):
        m, st = self.scene.model, self.scene.state
        R = _orthonormal(cam.rot)
        q = F.mat_to_wxyz(R)
        X = wp.array([wp.transform(wp.vec3(*cam.pos), wp.quat(q[1], q[2], q[3], q[0]))], dtype=wp.transformf,
                     device=self.scene.device)
        sim_radius = m.particle_radius
        m.particle_radius = self.render_radius
        try:
            m.bvh_refit_shapes(st)
            if m.particle_count:
                m.bvh_refit_particles(st)
            self.sensor.update(st, X, self._rays_for(cam.fovy), color_image=self.color, depth_image=self.depth,
                               forward_depth_image=self.fdepth, shape_index_image=self.index)
        finally:
            m.particle_radius = sim_radius
            if m.particle_count:
                m.bvh_refit_particles(st)
        packed = self.color.numpy()[0]
        rgb = np.stack([(packed >> s) & 0xFF for s in (0, 8, 16)], -1).astype(np.float32)
        idx = self.index.numpy()[0]
        hit = idx == PARTICLE_HIT
        if hit.any() and m.particle_count:
            rays = self._rays_for(cam.fovy).numpy()[:, :, 0, 1]
            d = self.depth.numpy()[0]
            dirs = rays[hit] @ R.T
            pts = np.asarray(cam.pos) + dirs / np.linalg.norm(dirs, axis=1, keepdims=True) * d[hit][:, None]
            pq = st.particle_q.numpy()
            _, nn = cKDTree(pq).query(pts)
            shade = rgb[hit].mean(1, keepdims=True) / 200.0
            rgb[hit] = np.clip(255.0 * self.particle_color[nn] * shade, 0, 255)
        rgb = rgb.astype(np.uint8)
        if not depth:
            return rgb
        fd = self.fdepth.numpy()[0]
        fd = np.where(fd > 0, fd, 0.0).astype(np.float32)
        return rgb, fd

    def pose_cv_base(self, cam: CameraPose) -> np.ndarray:
        """OpenCV camera -> robot base 4x4 transform (guava's pose_mat)."""
        T = np.eye(4)
        T[:3, :3] = _orthonormal(cam.rot) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = cam.pos
        return np.linalg.inv(F.base_to_world()) @ T
