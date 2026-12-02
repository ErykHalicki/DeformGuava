"""DaXBench Push-Rope and Whip-Rope on an elastic MPM rope."""
from __future__ import annotations

import numpy as np

import newton
import warp as wp

from .. import franka as F
from .. import geometry as G
from .. import materials as M
from ..camera import look_at
from ..scene import DeformableScene, MPMSettings
from .base import InitialRobot, Task, daxbench_reward, result

ROPE_LEN = 0.40
ROPE_R = 0.01
BINS = 40
SPACING = 0.005


def _curve(rng, length, amp, n=200):
    """Smooth planar curve of the given arc length with random gentle curvature, starting at the origin."""
    s = np.linspace(0, length, n)
    th0 = rng.uniform(0, 2 * np.pi)
    k = np.zeros(n)
    for f in (1, 2):
        k += rng.uniform(-1, 1) * np.sin(2 * np.pi * f * s / length + rng.uniform(0, 2 * np.pi)) / f
    theta = th0 + amp * np.cumsum(k) * (s[1] - s[0]) / length * 2 * np.pi
    pts = np.zeros((n, 2))
    pts[1:] = np.cumsum(np.stack([np.cos(theta[:-1]), np.sin(theta[:-1])], 1) * (s[1] - s[0]), 0)
    return pts


class RopeTask(Task):
    goal_rgba = (0.1, 0.8, 0.3)

    def centerline(self, p, s, bins=BINS):
        idx = np.minimum((s * bins).astype(int), bins - 1)
        c = np.zeros((bins, 3))
        for k in range(bins):
            m = idx == k
            c[k] = p[m].mean(0) if m.any() else np.nan
        return c

    def rope_distance(self, scene):
        p = scene.group_positions("rope")
        c = self.centerline(p, self.s)
        d1 = np.nanmean(np.linalg.norm(c - self.goal, axis=1))
        d2 = np.nanmean(np.linalg.norm(c[::-1] - self.goal, axis=1))
        return float(min(d1, d2))

    def distance(self, scene):
        return self.rope_distance(scene)

    def _add_goal_marker(self, scene):
        verts = self.goal[:, :2]
        for a, b in zip(verts[:-1], verts[1:]):
            mid = 0.5 * (a + b)
            ln = np.linalg.norm(b - a)
            ang = np.arctan2(b[1] - a[1], b[0] - a[0])
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
            scene.builder.add_shape_box(
                -1, xform=wp.transform(wp.vec3(mid[0], mid[1], F.TABLE_TOP_Z + 0.0008),
                                       wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(ang))),
                hx=0.5 * ln + 0.001, hy=0.007, hz=0.0008, cfg=cfg, color=self.goal_rgba)

    def _add_rope(self, scene, centerline):
        pts, s = G.rope_points(centerline, ROPE_R, SPACING)
        self.s = s
        scene.add_particles("rope", pts, SPACING, M.ROPE)

    def mpm_settings(self):
        return MPMSettings(voxel_size=0.01, substeps=8, max_active_cells=12288, max_iterations=40,
                           finger_adhesion=0.0)


class PushRope(RopeTask):
    name = "newton_push_rope"
    daxbench_name = "Push-Rope"
    instruction = "Push the rope with the closed gripper until it lies along the green curve."
    horizon = 100000
    success_distance = 0.04
    video_camera = look_at((0.62, -0.30, 1.45), (0.05, 0.0, 0.82), 42)

    def object_names(self):
        return {"rope": "rope"}

    def build(self, scene: DeformableScene, rng):
        c0 = np.array([0.04, 0.0]) + rng.uniform([-0.03, -0.04], [0.03, 0.04])
        path = _curve(rng, ROPE_LEN, 1.0, 200)
        path = path - path.mean(0) + c0
        z = F.TABLE_TOP_Z + ROPE_R + 0.001
        self._add_rope(scene, np.concatenate([path, np.full((len(path), 1), z)], 1))
        goal_path = _curve(np.random.default_rng(int(rng.integers(1 << 30))), ROPE_LEN, 0.2, 200)
        th = rng.uniform(0, 2 * np.pi)
        goal2d = goal_path - goal_path.mean(0)
        n = len(goal2d)
        s_goal = np.linspace(0, 1, BINS)
        arc = np.linspace(0, 1, n)
        self.goal = np.stack([np.interp(s_goal, arc, goal2d[:, 0]) + 0.05, np.interp(s_goal, arc, goal2d[:, 1]),
                              np.full(BINS, F.TABLE_TOP_Z + ROPE_R)], 1)
        self._add_goal_marker(scene)

    def initial_robot(self, scene, rng):
        R = F.down_rotation(np.pi / 2)
        q = F.ik(np.array([0.22, -0.22, 0.92]) - F.BASE_POS, R, F.HOME_JOINTS, iters=300)
        return InitialRobot(q, 0.0)

    def score(self, scene):
        d = self.rope_distance(scene)
        return result({"rope_on_goal": d < self.success_distance},
                      {"mean_distance_to_goal": d, "daxbench_reward": daxbench_reward(d)})


class WhipRope(RopeTask):
    """The goal is the rope configuration reached by a hidden whip rollout, as in DaXBench's reference goals."""

    name = "newton_whip_rope"
    daxbench_name = "Whip-Rope"
    instruction = "Hold the rope by one end and whip it so that it lands along the green curve."
    horizon = 100000
    success_distance = 0.08
    video_camera = look_at((0.62, -0.40, 1.35), (0.05, 0.02, 0.83), 45)

    def __init__(self):
        self.layout_seed: int | None = None

    def object_names(self):
        return {"rope": "rope"}

    def _layout(self, rng):
        if self.layout_seed is None:
            self.layout_seed = int(rng.integers(1 << 30))
        r = np.random.default_rng(self.layout_seed)
        self.flick = dict(angle=float(np.deg2rad(r.uniform(45, 80))), lift=float(r.uniform(0.14, 0.22)),
                          back=float(r.uniform(0.09, 0.14)), reach=float(r.uniform(0.08, 0.14)), snap=3)
        z = F.TABLE_TOP_Z + ROPE_R + 0.001
        self.hold = np.array([-0.12 + r.uniform(-0.02, 0.02), -0.10 + r.uniform(-0.02, 0.02), z])
        t = np.linspace(0, 1, 100)
        wob = 0.03 * np.sin(2 * np.pi * 1.5 * t + r.uniform(0, 2 * np.pi))
        return np.stack([self.hold[0] + ROPE_LEN * t, self.hold[1] + wob - wob[0], np.full_like(t, z)], 1)

    def build(self, scene: DeformableScene, rng):
        path = self._layout(rng)
        self._add_rope(scene, path)
        if getattr(self, "hidden", False):
            self.goal = np.zeros((BINS, 3))
            return
        self.goal = self._reference_goal()
        self._add_goal_marker(scene)

    def _reference_goal(self):
        import pathlib
        key = f"whip_goal_{self.layout_seed}.npy"
        cache = pathlib.Path.home() / ".cache" / "newton_deformables"
        cache.mkdir(parents=True, exist_ok=True)
        if (cache / key).exists():
            return np.load(cache / key)
        from ..env import NewtonRoboEnv
        from ..scripted import Scripted
        from .. import demos
        hidden = WhipRope()
        hidden.hidden = True
        hidden.layout_seed = self.layout_seed
        env = NewtonRoboEnv(hidden, device=str(self._device), render=False)
        env.reset(seed=0)
        demos.whip_rope_demo(Scripted(env))
        goal = hidden.centerline(env.scene.group_positions("rope"), hidden.s)
        goal[:, 2] = F.TABLE_TOP_Z + ROPE_R
        np.save(cache / key, goal)
        return goal

    def initial_robot(self, scene, rng):
        R = F.down_rotation(np.pi / 2)
        tcp = self.hold + np.array([0.0, 0.0, 0.004])
        q = F.ik(tcp - F.BASE_POS, R, F.HOME_JOINTS, iters=400)
        pts = scene._particles[0]
        near = np.nonzero((np.linalg.norm(pts - self.hold, axis=1) < 0.02) & (self.s < 0.12))[0]
        return InitialRobot(q, 0.004, grasp_particles=near)

    def score(self, scene):
        d = self.rope_distance(scene)
        return result({"rope_on_goal": d < self.success_distance},
                      {"mean_distance_to_goal": d, "daxbench_reward": daxbench_reward(d)})
