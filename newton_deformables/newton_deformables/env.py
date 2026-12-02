"""guava-compatible environment backed by the Newton MPM scene.

``NewtonRoboEnv`` exposes the public surface of ``guava.sim.env.RoboEnv`` (reset, step
with an 8-D [7 joints, gripper] action, joint/gripper queries, eef poses in the robot
base frame, cameras), so guava's ``RobotArm`` + ``IKPoseSolver`` and the tool layer
drive it unchanged. ``env.rob`` is the task wrapper (score / reward / instruction).
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import warp as wp

from . import franka as F
from .camera import ROBOSUITE_CAMERAS, CameraPose, RGBDCamera, intrinsics
from .scene import DeformableScene
from .tasks.base import Task


def _default_cfg(task_name: str):
    try:
        from guava.config import SimConfig
        return SimConfig(task=task_name)
    except ImportError:
        cam = SimpleNamespace(name="frontview", width=512, height=512)
        rnd = SimpleNamespace(seed=None, colors=False, lighting=False)
        return SimpleNamespace(task=task_name, motion_speed=1.0, camera=cam, camera_views=[], visualize=False,
                               randomize=rnd, perception="sam3", object_aliases={})


class _SimData:
    def __init__(self, env):
        self._env = env

    @property
    def time(self):
        s = self._env.scene
        return 0.0 if s is None else s.sim_time


class _SimShim:
    """The two mujoco-sim members guava touches outside the robosuite-specific helpers."""

    def __init__(self, env: "NewtonRoboEnv"):
        self._env = env
        self.data = _SimData(env)

    def forward(self):
        return None

    def __getattr__(self, item):
        raise AttributeError(f"Newton scene has no mujoco sim attribute {item!r}")


class NewtonTaskEnv:
    """Stands in for the robosuite task object (``RoboEnv.rob``)."""

    def __init__(self, env: "NewtonRoboEnv"):
        self._env = env
        self.sim = _SimShim(env)
        self._release_called = False
        self.control_freq = int(round(1.0 / DeformableScene.CONTROL_DT))
        self.table_offset = np.array([0.0, 0.0, F.TABLE_TOP_Z])
        self.table_full_size = (2 * F.TABLE_HALF[0], 2 * F.TABLE_HALF[1], 2 * F.TABLE_HALF[2])
        self._scoring_camera = "frontview"

    @property
    def task(self) -> Task:
        return self._env.task

    @property
    def scene(self) -> DeformableScene:
        return self._env.scene

    @property
    def task_instruction(self) -> str:
        return self.task.instruction

    def score(self):
        return self.task.score(self.scene)

    def reward(self, action=None):
        if self.score()['success']:
            return 1.0
        return min(self.task.reward(self.scene), float(np.nextafter(1.0, 0.0)))

    def _check_success(self):
        return self.score()['success']

    def reset_scoring(self):
        return None

    def close(self):
        return None


class NewtonRoboEnv:
    """Drop-in for ``guava.sim.env.RoboEnv`` on a Newton MPM scene."""

    def __init__(self, task: Task, cfg=None, device: str | None = None, camera_width: int | None = None,
                 camera_height: int | None = None, render: bool = True):
        self.task = task
        self.cfg = cfg if cfg is not None else _default_cfg(task.name)
        self.device = device
        self.scene: DeformableScene | None = None
        self.camera: RGBDCamera | None = None
        self.rob = NewtonTaskEnv(self)
        self._cam_cfg = None
        self._gripper_fraction = 1.0
        self._current_joints = np.zeros(7)
        self._sim_steps = 0
        self._trial_idx = 0
        self._episode_done = False
        self._video = None
        self._cameras: dict[str, CameraPose] = dict(ROBOSUITE_CAMERAS)
        if task.video_camera is not None:
            self._cameras["taskview"] = task.video_camera
        self._cam_size = (camera_width, camera_height)
        self.render_enabled = render
        task._device = device or "cpu"

    def reset(self, seed: int | None = None) -> dict:
        rand_cfg = self.cfg.randomize
        eff = seed if seed is not None else (rand_cfg.seed + self._trial_idx if rand_cfg.seed is not None else None)
        rng = np.random.default_rng(eff)
        scene = DeformableScene(self.device, self.task.mpm_settings())
        self.task.build(scene, rng)
        scene.finalize()
        init = self.task.initial_robot(scene, rng)
        scene.set_rigid_attachments(init.rigid_attach)
        scene.reset_robot(init.q7, init.finger)
        if init.grasp_particles is not None:
            scene._grasp(np.asarray(init.grasp_particles))
            scene.finger_blocked = True
        scene.reset_solver()
        self.scene = scene
        w = self._cam_size[0] or self.cfg.camera.width
        h = self._cam_size[1] or self.cfg.camera.height
        self.camera = RGBDCamera(scene, w, h) if self.render_enabled else None
        self._gripper_fraction = init.finger / F.FINGER_MAX
        self._current_joints = np.array(init.q7, dtype=np.float64)
        self._episode_done = False
        self._sim_steps = 0
        self._trial_idx += 1
        self.rob._release_called = False
        if self.cfg.camera_views:
            name = str(np.random.default_rng(eff).choice(self.cfg.camera_views))
            self.set_camera(replace(self.cfg.camera, name=name))
        else:
            self.set_camera(self.cfg.camera)
        for _ in range(5):
            self.step(self.build_action(self._current_joints))
        self._sim_steps = 0
        return self.obs()

    def step(self, action: np.ndarray) -> None:
        if self._episode_done:
            raise RuntimeError("Episode terminated (horizon reached).")
        action = np.asarray(action, dtype=np.float64)
        frac = float(np.clip((1.0 - action[7]) / 2.0, 0.0, 1.0))
        self.scene.control_step(action[:7], frac * F.FINGER_MAX)
        if self._video is not None:
            self._video.on_step()
        self._sim_steps += 1
        if self._sim_steps >= self.task.horizon:
            self._episode_done = True

    def joint_positions(self) -> np.ndarray:
        return self.scene.q[:7].copy()

    def gripper_qpos(self) -> float:
        return float(self.scene.q[7])

    def build_action(self, joints: np.ndarray) -> np.ndarray:
        g = 1.0 - self._gripper_fraction * 2.0
        return np.concatenate([np.asarray(joints, dtype=np.float64)[:7], [g]])

    def _settle(self, n: int = 10) -> None:
        for _ in range(n):
            self.step(self.build_action(self._current_joints))

    def set_camera(self, cfg) -> None:
        if cfg.name not in self._cameras:
            raise KeyError(f"Unknown camera {cfg.name!r}; available: {list(self._cameras)}")
        self._cam_cfg = cfg
        self.rob._scoring_camera = cfg.name

    def add_camera(self, name: str, pose: CameraPose) -> None:
        self._cameras[name] = pose

    def capture(self) -> np.ndarray:
        cfg = self._cam_cfg or self.cfg.camera
        return self.camera.render(self._cameras[cfg.name])

    def capture_with_depth(self):
        """(rgb, metric depth, K, OpenCV-camera->base 4x4) exactly as guava's _capture_with_depth returns."""
        cfg = self._cam_cfg or self.cfg.camera
        pose = self._cameras[cfg.name]
        rgb, depth = self.camera.render(pose, depth=True)
        K = intrinsics(self.camera.width, self.camera.height, pose.fovy)
        return rgb, depth, K, self.camera.pose_cv_base(pose)

    def base_to_world(self) -> np.ndarray:
        return F.base_to_world()

    def base_wxyz_xyz(self) -> np.ndarray:
        return np.concatenate([[1.0, 0.0, 0.0, 0.0], F.BASE_POS])

    def eef_wxyz_xyz(self) -> np.ndarray:
        T = F.eef_pose_base(self.scene.q)
        return np.concatenate([F.mat_to_wxyz(T[:3, :3]), T[:3, 3] + F.BASE_POS])

    def eef_pose_base(self) -> tuple[np.ndarray, np.ndarray]:
        T = F.eef_pose_base(self.scene.q)
        return T[:3, 3].copy(), F.mat_to_wxyz(T[:3, :3])

    def obs(self) -> dict:
        pos, quat = self.eef_pose_base()
        return {
            "robot0_joint_pos": self.joint_positions(),
            "robot0_eef_pos": pos + F.BASE_POS,
            "robot0_eef_quat": np.roll(quat, -1),
            "robot0_gripper_qpos": np.array([self.gripper_qpos(), -self.gripper_qpos()]),
            "particle_q": self.scene.state.particle_q.numpy(),
        }

    def particles(self, group: str | None = None) -> np.ndarray:
        if group is None:
            return self.scene.state.particle_q.numpy()
        return self.scene.group_positions(group)


def make_newton_env(task_name: str, cfg=None, device: str | None = None, **kw) -> NewtonRoboEnv:
    from .tasks import TASKS
    wp.config.quiet = True
    return NewtonRoboEnv(TASKS[task_name](), cfg, device=device, **kw)
