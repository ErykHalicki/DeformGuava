"""DaXBench Push-Rope and Whip-Rope on the DLO-Lab discrete elastic rod."""
from __future__ import annotations


import numpy as np
from deform_guava import CACHE

import genesis as gs
from genesis.engine.solvers.rod_solver import RodMaterial

from .. import franka as F
from .. import geometry as G
from ..camera import look_at
from ..scene import GenesisScene, SimSettings, to_np
from .base import InitialRobot, Task, daxbench_reward, result

ROPE_LEN = 0.40
ROPE_R = 0.006
N_VERTS = 41
BINS = 40
GOAL_COLOR = (0.1, 0.8, 0.3)
ROPE_COLOR = (0.80, 0.18, 0.18)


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


def resample(path: np.ndarray, n: int) -> np.ndarray:
    """n points equally spaced in arc length along a polyline."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, path[:, k]) for k in range(path.shape[1])], 1)


class RopeTask(Task):
    def sim_settings(self):
        return SimSettings(substep_dt=1e-3, precision="64", table_friction=0.5)

    def material(self):
        return RodMaterial(segment_radius=ROPE_R, segment_mass=0.003, K=1e5, E=5e4, G=2.5e5, plastic_yield=np.inf,
                           use_inextensible=False)

    def centerline_of(self, scene) -> np.ndarray:
        return resample(scene.positions("rope"), BINS)

    def rope_distance(self, scene):
        c = self.centerline_of(scene)
        d1 = np.mean(np.linalg.norm(c - self.goal, axis=1))
        d2 = np.mean(np.linalg.norm(c[::-1] - self.goal, axis=1))
        return float(min(d1, d2))

    def distance(self, scene):
        return self.rope_distance(scene)

    def object_names(self):
        return {"rope": "rope"}

    def _add_rope(self, scene: GenesisScene, path_xyz: np.ndarray):
        verts = resample(path_xyz, N_VERTS)
        self.rope = scene.gs.sim.rod_solver.add_rod(vertices=verts, material=self.material(),
                                                    surface=gs.surfaces.Default(color=ROPE_COLOR))
        scene.handles.entities["rope"] = self.rope
        scene.handles.positions["rope"] = lambda: to_np(self.rope.get_pos()).reshape(-1, 3)

    def _add_goal_marker(self, scene: GenesisScene):
        scene.add_visual_mesh("goal", G.strip_mesh(self.goal[:, :2], F.TABLE_TOP_Z, 0.012, 0.0016), GOAL_COLOR)

    def score(self, scene):
        d = self.rope_distance(scene)
        return result({"rope_on_goal": d < self.success_distance},
                      {"mean_distance_to_goal": d, "daxbench_reward": daxbench_reward(d)})


class PushRope(RopeTask):
    name = "genesis_push_rope"
    daxbench_name = "Push-Rope"
    instruction = "Push the rope with the closed gripper until it lies along the green curve."
    success_distance = 0.04
    video_camera = look_at((0.78, -0.50, 1.32), (0.04, 0.0, 0.80), 38)

    def build(self, scene: GenesisScene, rng):
        c0 = np.array([0.04, 0.0]) + rng.uniform([-0.03, -0.04], [0.03, 0.04])
        path = _curve(rng, ROPE_LEN, 1.0, 200)
        path = path - path.mean(0) + c0
        z = F.TABLE_TOP_Z + ROPE_R + 0.001
        self._add_rope(scene, np.concatenate([path, np.full((len(path), 1), z)], 1))
        goal_path = _curve(np.random.default_rng(int(rng.integers(1 << 30))), ROPE_LEN, 0.2, 200)
        goal2d = resample(goal_path - goal_path.mean(0), BINS)
        self.goal = np.concatenate([goal2d + [0.05, 0.0], np.full((BINS, 1), F.TABLE_TOP_Z + ROPE_R)], 1)
        self._add_goal_marker(scene)

    def initial_robot(self, scene, rng):
        R = F.down_rotation(np.pi / 2)
        q = F.ik(np.array([0.22, -0.22, 0.92]) - F.BASE_POS, R, F.HOME_JOINTS, iters=300)
        return InitialRobot(q, 0.0)


class WhipRope(RopeTask):
    """The goal is the rope configuration reached by a hidden whip rollout, as in DaXBench's reference goals."""

    name = "genesis_whip_rope"
    daxbench_name = "Whip-Rope"
    instruction = "Hold the rope by one end and whip it so that it lands along the green curve."
    success_distance = 0.08
    video_camera = look_at((0.80, -0.55, 1.35), (0.06, 0.04, 0.82), 42)
    hidden = False

    def __init__(self):
        self.layout_seed: int | None = None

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

    def build(self, scene: GenesisScene, rng):
        self._add_rope(scene, self._layout(rng))
        if self.hidden:
            self.goal = np.zeros((BINS, 3))
            return
        self.goal = self._reference_goal()
        self._add_goal_marker(scene)

    def _reference_goal(self):
        cache = CACHE / "rope"
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"whip_goal_v3_{self.layout_seed}.npy"
        if path.exists():
            return np.load(path)
        from deform_guava.demos import demos
        from deform_guava.sim.env import GenesisRoboEnv
        from deform_guava.demos.scripted import Scripted
        hidden = WhipRope()
        hidden.hidden = True
        hidden.layout_seed = self.layout_seed
        env = GenesisRoboEnv(hidden, render=False)
        env.reset(seed=0)
        demos.whip_rope_demo(Scripted(env))
        goal = hidden.centerline_of(env.scene)
        goal[:, 2] = F.TABLE_TOP_Z + ROPE_R
        env.close()
        np.save(path, goal)
        return goal

    def initial_robot(self, scene, rng):
        R = F.down_rotation(0.0)
        q = F.ik(self.hold + np.array([0.0, 0.0, 0.008]) - F.BASE_POS, R, F.HOME_JOINTS, iters=400)
        return InitialRobot(q, ROPE_R)

    def after_reset(self, scene: GenesisScene):
        scene.finger_hold = ROPE_R
        self.rope.attach_to_link(scene.hand, [0, 1])
