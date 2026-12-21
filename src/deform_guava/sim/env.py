"""Robot environment backed by a Genesis scene.

``GenesisRoboEnv`` steps a [joints, gripper] action per arm of the task's rig, concatenated in the rig's arm order
(8-D for the Franka, 14-D for the two YAM arms), and exposes joint/gripper queries, eef poses in an arm's base frame
and cameras: the rig's fixed views and its link-mounted ones (``mounted_cameras``), all read by name. The queries
take the arm's index or name and default to the first arm. ``env.rob`` is the task wrapper (score / reward /
instruction).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import backdrop as B
from .camera import CameraPose, MountedCamera, intrinsics, pose_cv_base
from .kinematics import mat_to_wxyz
from .nyx import Nyx
from .rig import RIGS
from .scene import GenesisScene
from .tasks.base import InitialRobot, Task


def task_cameras(task: Task) -> dict[str, CameraPose | MountedCamera]:
    """The cameras of the task's rig, fixed and mounted, plus ``taskview``: the task's video view placed on the rig,
    or the rig's video camera when the task has none."""
    rig = RIGS[task.rig]
    cameras: dict[str, CameraPose | MountedCamera] = dict(rig.cameras)
    video = rig.view(*task.video_view) if task.video_view is not None else rig.video_camera
    if video is not None:
        cameras["taskview"] = video
    return cameras


class GenesisTaskEnv:
    def __init__(self, env: "GenesisRoboEnv"):
        self._env = env
        self._release_called = False
        self._scoring_camera = "frontview"
        self.control_freq = int(round(1.0 / GenesisScene.CONTROL_DT))
        self.table_offset = np.array([*env.rig.table_center, env.rig.table_top_z])
        self.table_full_size = tuple(2 * h for h in env.rig.table_half)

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
                 video_size: int | None = None, backdrop: str | None = "auto", nyx: Nyx | None = None):
        self.task = task
        self.rig = RIGS[task.rig]
        self.cfg = cfg if cfg is not None else SimpleNamespace(task=task.name, camera=SimpleNamespace(name="frontview"))
        self.scene: GenesisScene | None = None
        self.rob = GenesisTaskEnv(self)
        self._cameras = task_cameras(task)
        self._cam_size = (camera_width, camera_height)
        self._video_size = video_size
        self._cam_name = self.cfg.camera.name
        self.render_enabled = render
        self.backdrop = backdrop
        self.nyx = nyx
        self._gripper_fraction = 1.0
        self._current_joints = np.zeros(7)
        self._sim_steps = 0
        self._cam_cfg = None
        self._video = None
        self._trial_idx = 0

    @property
    def sim_time(self) -> float:
        return 0.0 if self.scene is None else self.scene.sim_time

    def reset(self, seed: int | None = None) -> dict:
        self.close()
        rng = np.random.default_rng(seed)
        scene = GenesisScene(self.task.sim_settings(), self.rig, self._cameras, self._cam_size, self.render_enabled,
                             self._video_size,
                             backdrop=B.choose(self.backdrop, seed) if self.render_enabled else None, nyx=self.nyx)
        self.task.build(scene, rng)
        scene.build()
        init = self.task.initial_robot(scene, rng)
        inits = [init] if isinstance(init, InitialRobot) else list(init)
        for arm, i in zip(scene.arms, inits):
            arm.reset(i.q, i.finger)
        self.task.after_reset(scene)
        self.scene = scene
        frac = [i.finger / arm.model.finger_max for arm, i in zip(scene.arms, inits)]
        self._gripper_fraction = frac[0] if len(frac) == 1 else np.array(frac)
        self._current_joints = np.concatenate([np.asarray(i.q, dtype=np.float64) for i in inits])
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
        joints, fingers, k = [], [], 0
        for spec in self.rig.arms:
            n = spec.model.n
            joints.append(action[k:k + n])
            fingers.append(float(np.clip((1.0 - action[k + n]) / 2.0, 0.0, 1.0)) * spec.model.finger_max)
            k += n + 1
        if len(joints) == 1:
            self.scene.control_step(joints[0], fingers[0])
        else:
            self.scene.control_step(joints, fingers)
        if self._video is not None:
            self._video.on_step()
        self._sim_steps += 1

    def joint_positions(self, arm: int | str = 0) -> np.ndarray:
        a = self.scene.arm(arm)
        return a.measured_q()[:a.n]

    def gripper_qpos(self, arm: int | str = 0) -> float:
        a = self.scene.arm(arm)
        return float(a.measured_q()[a.n])

    def build_action(self, joints: np.ndarray) -> np.ndarray:
        """The action holding every arm's joints (concatenated in the rig's arm order) at the env's gripper
        fractions."""
        joints = np.asarray(joints, dtype=np.float64)
        g = 1.0 - np.atleast_1d(self._gripper_fraction) * 2.0
        parts, k = [], 0
        for spec, gi in zip(self.rig.arms, g):
            parts += [joints[k:k + spec.model.n], [gi]]
            k += spec.model.n
        return np.concatenate(parts)

    def _settle(self, n: int = 10) -> None:
        for _ in range(n):
            self.step(self.build_action(self._current_joints))

    def set_camera(self, cfg) -> None:
        if cfg.name not in self._cameras:
            raise KeyError(f"Unknown camera {cfg.name!r}; available: {list(self._cameras)}")
        self._cam_cfg = cfg
        self._cam_name = cfg.name
        self.rob._scoring_camera = cfg.name

    def add_camera(self, name: str, pose: CameraPose | MountedCamera) -> None:
        self._cameras[name] = pose

    def mounted_cameras(self) -> list[str]:
        return [name for name, cam in self._cameras.items() if isinstance(cam, MountedCamera)]

    def camera_size(self, name: str | None = None) -> tuple[int, int]:
        return tuple(getattr(self._cameras[name or self._cam_name], "size", None) or self._cam_size)

    def capture(self, name: str | None = None) -> np.ndarray:
        return self.scene.render(name or self._cam_name)

    def capture_video(self) -> np.ndarray:
        return self.scene.render(self._cam_name if self._video_size is None else f"{self._cam_name}/video")

    def capture_with_depth(self, name: str | None = None, arm: int | str | None = None):
        """(rgb, metric depth, K, OpenCV-camera -> arm base 4x4). The base is ``arm``'s, by default the arm that
        carries a mounted camera and the first arm for a fixed one."""
        name = name or self._cam_name
        rgb, depth = self.scene.render(name, depth=True)
        pose = self.scene.camera_pose(name)
        K = intrinsics(*self.camera_size(name), pose.fovy)
        if arm is None:
            arm = getattr(self._cameras[name.split("/")[0]], "robot", None)
        return rgb, depth, K, pose_cv_base(pose, self.base_to_world(arm))

    def base_to_world(self, arm: int | str | None = 0) -> np.ndarray:
        return self.rig.arms[self.rig.arm_index(arm)].base()

    def base_wxyz_xyz(self, arm: int | str = 0) -> np.ndarray:
        spec = self.rig.arms[self.rig.arm_index(arm)]
        return np.concatenate([spec.base_quat(), spec.base_pos])

    def eef_wxyz_xyz(self, arm: int | str = 0) -> np.ndarray:
        a = self.scene.arm(arm)
        T = a.eef_world(a.measured_q())
        return np.concatenate([mat_to_wxyz(T[:3, :3]), T[:3, 3]])

    def eef_pose_base(self, arm: int | str = 0) -> tuple[np.ndarray, np.ndarray]:
        a = self.scene.arm(arm)
        T = a.model.eef_pose(a.measured_q())
        return T[:3, 3].copy(), mat_to_wxyz(T[:3, :3])

    def obs(self) -> dict:
        """robosuite-style observations, ``robot<i>_*`` for the rig's i-th arm."""
        out = {}
        for i, a in enumerate(self.scene.arms):
            T = a.eef_world(a.measured_q())
            g = self.gripper_qpos(i)
            out.update({
                f"robot{i}_joint_pos": self.joint_positions(i),
                f"robot{i}_eef_pos": T[:3, 3].copy(),
                f"robot{i}_eef_quat": np.roll(self.eef_pose_base(i)[1], -1),
                f"robot{i}_gripper_qpos": np.array([g, -g]),
            })
        return out


def make_genesis_env(task_name: str, rig: str | None = None, **kw) -> GenesisRoboEnv:
    """The task's env. ``rig`` runs the task on another rig than its own (``rig.RIGS``), framed by that rig's video
    camera: a task's ``video_view`` is set for its own rig's arms and table."""
    from .tasks import TASKS
    task = TASKS[task_name]()
    if rig is not None and rig != task.rig:
        task.rig = rig
        task.video_view = None
    return GenesisRoboEnv(task, **kw)
