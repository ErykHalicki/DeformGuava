"""guava-compatible environment backed by the Genesis scene.

``GenesisRoboEnv`` exposes the public surface of ``guava.sim.env.RoboEnv`` (reset, step with an 8-D
[7 joints, gripper] action, joint/gripper queries, eef poses in the robot base frame, cameras). ``env.rob``
is the task wrapper (score / reward / instruction).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import franka as F
from .camera import ROBOSUITE_CAMERAS, CameraPose, intrinsics, pose_cv_base
from .scene import GenesisScene
from .tasks.base import Task


class _SimData:
    def __init__(self, env):
        self._env = env

    @property
    def time(self):
        s = self._env.scene
        return 0.0 if s is None else s.sim_time


class _SimShim:
    """The mujoco-sim members guava touches outside the robosuite-specific helpers."""

    def __init__(self, env):
        self.data = _SimData(env)

    def forward(self):
        return None

    def __getattr__(self, item):
        raise AttributeError(f"Genesis scene has no mujoco sim attribute {item!r}")


class GenesisTaskEnv:
    """Stands in for the robosuite task object (``RoboEnv.rob``)."""

    def __init__(self, env: "GenesisRoboEnv"):
        self._env = env
        self.sim = _SimShim(env)
        self._release_called = False
        self._scoring_camera = "frontview"
        self.control_freq = int(round(1.0 / GenesisScene.CONTROL_DT))
        self.table_offset = np.array([0.0, 0.0, F.TABLE_TOP_Z])
        self.table_full_size = (2 * F.TABLE_HALF[0], 2 * F.TABLE_HALF[1], 2 * F.TABLE_HALF[2])

    @property
    def task_instruction(self) -> str:
        return self._env.task.instruction

    def score(self):
        return self._env.task.score(self._env.scene)

    def reward(self, action=None):
        if self.score()["success"]:
            return 1.0
        return min(self._env.task.reward(self._env.scene), float(np.nextafter(1.0, 0.0)))

    def _check_success(self):
        return self.score()["success"]

    def reset_scoring(self):
        return None

    def close(self):
        return None


class GenesisRoboEnv:
    def __init__(self, task: Task, cfg=None, camera_width: int = 640, camera_height: int = 480, render: bool = True,
                 video_size: int | None = None):
        self.task = task
        self.cfg = cfg if cfg is not None else SimpleNamespace(task=task.name, camera=SimpleNamespace(name="frontview"))
        self.scene: GenesisScene | None = None
        self.rob = GenesisTaskEnv(self)
        self._cameras: dict[str, CameraPose] = dict(ROBOSUITE_CAMERAS)
        if task.video_camera is not None:
            self._cameras["taskview"] = task.video_camera
        self._cam_size = (camera_width, camera_height)
        self._video_size = video_size
        self._cam_name = self.cfg.camera.name
        self.render_enabled = render
        self._gripper_fraction = 1.0
        self._current_joints = np.zeros(7)
        self._sim_steps = 0
        self._cam_cfg = None
        self._video = None
        self._trial_idx = 0

    def reset(self, seed: int | None = None) -> dict:
        self.close()
        rng = np.random.default_rng(seed)
        scene = GenesisScene(self.task.sim_settings(), self._cameras, self._cam_size, self.render_enabled, self._video_size)
        self.task.build(scene, rng)
        scene.build()
        init = self.task.initial_robot(scene, rng)
        scene.reset_robot(init.q7, init.finger)
        self.task.after_reset(scene)
        self.scene = scene
        self._gripper_fraction = init.finger / F.FINGER_MAX
        self._current_joints = np.array(init.q7, dtype=np.float64)
        for _ in range(5):
            self.step(self.build_action(self._current_joints))
        self._sim_steps = 0
        return self.obs()

    def close(self):
        if self.scene is not None:
            self.scene.gs.destroy()
            self.scene = None

    def step(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float64)
        frac = float(np.clip((1.0 - action[7]) / 2.0, 0.0, 1.0))
        self.scene.control_step(action[:7], frac * F.FINGER_MAX)
        if self._video is not None:
            self._video.on_step()
        self._sim_steps += 1

    def joint_positions(self) -> np.ndarray:
        return self.scene.measured_q()[:7]

    def gripper_qpos(self) -> float:
        return float(self.scene.measured_q()[7])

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
        self._cam_name = cfg.name
        self.rob._scoring_camera = cfg.name

    def add_camera(self, name: str, pose: CameraPose) -> None:
        self._cameras[name] = pose

    def capture(self, name: str | None = None) -> np.ndarray:
        return self.scene.render(name or self._cam_name)

    def capture_video(self) -> np.ndarray:
        return self.scene.render(self._cam_name if self._video_size is None else f"{self._cam_name}/video")

    def capture_with_depth(self, name: str | None = None):
        """(rgb, metric depth, K, OpenCV-camera->base 4x4) as guava's _capture_with_depth returns."""
        name = name or self._cam_name
        pose = self._cameras[name]
        rgb, depth = self.scene.render(name, depth=True)
        K = intrinsics(*self._cam_size, pose.fovy)
        return rgb, depth, K, pose_cv_base(pose)

    def base_to_world(self) -> np.ndarray:
        return F.base_to_world()

    def base_wxyz_xyz(self) -> np.ndarray:
        return np.concatenate([[1.0, 0.0, 0.0, 0.0], F.BASE_POS])

    def eef_wxyz_xyz(self) -> np.ndarray:
        T = F.eef_pose_base(self.scene.measured_q())
        return np.concatenate([F.mat_to_wxyz(T[:3, :3]), T[:3, 3] + F.BASE_POS])

    def eef_pose_base(self) -> tuple[np.ndarray, np.ndarray]:
        T = F.eef_pose_base(self.scene.measured_q())
        return T[:3, 3].copy(), F.mat_to_wxyz(T[:3, :3])

    def obs(self) -> dict:
        pos, quat = self.eef_pose_base()
        return {
            "robot0_joint_pos": self.joint_positions(),
            "robot0_eef_pos": pos + F.BASE_POS,
            "robot0_eef_quat": np.roll(quat, -1),
            "robot0_gripper_qpos": np.array([self.gripper_qpos(), -self.gripper_qpos()]),
        }


def make_genesis_env(task_name: str, **kw) -> GenesisRoboEnv:
    from .tasks import TASKS
    return GenesisRoboEnv(TASKS[task_name](), **kw)
