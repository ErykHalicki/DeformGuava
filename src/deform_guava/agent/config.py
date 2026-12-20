from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal
import numpy as np


@dataclass
class CameraConfig:
    name: str = "frontview"
    width: int = 512
    height: int = 512
    video_size: int | None = None
    """Square resolution of a separate episode-video camera at the same pose; None records the observation camera."""


@dataclass
class SimConfig:
    task: str = "can_in_bin"
    motion_speed: float = 1.0   # 1.0 = full speed; 0.5 = half speed (more waypoints)
    camera: CameraConfig = field(default_factory=CameraConfig)
    object_aliases: dict[str, str] = field(default_factory=dict)
    """Maps prompt names → simulator body names, e.g. {"red cube": "cubeA"}."""
    backdrop: str | None = "auto"
    """HDRI behind the scene: "auto" deals one per seed, a name pins it, "none" keeps the plain room."""


@dataclass
class RobotConfig:
    ik_backend: str = "pybullet"
    sam3_url: str | None = "http://127.0.0.1:8114"
    sam3_debug: bool = False
    """Save SAM3 segmentation overlays to {output_dir}/debug_sam3/ for inspection."""
    bbox_debug: bool = False
    """Save segmented pointcloud and AABB as .ply to {output_dir}/debug_bbox/ for inspection."""
    motion_debug: bool = False
    """Print IK target/FK and joint-controller tracking residuals each move."""
    tcp_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    grasp_stall_delta: float = 2e-4   # finger joint delta below which grasp stalled
    grasp_steps_per_iter: int = 10    # sim steps per gripper increment
    grasp_max_iters: int = 20
    # Arm joint limits (rad). Defaults are the Franka Panda spec — override per
    # robot when adding new arms. `joint_rest` is the null-space bias for IK.
    joint_lower: list[float] = field(default_factory=lambda: [
        -2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
    joint_upper: list[float] = field(default_factory=lambda: [
         2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973])
    joint_rest: list[float] = field(default_factory=lambda: [
         0.0,    -0.785,   0.0,    -2.356,   0.0,     1.571,   0.785 ])
    # Home joint configuration (rad). Defaults are Franka Panda init_qpos.
    home_joints: list[float] = field(default_factory=lambda: [
         0.0, -np.pi/36,   0.0, -np.pi/2 - np.pi/3,   0.0, np.pi - 0.49, np.pi/4 ])


@dataclass
class LLMConfig:
    base_url: str = "https://openrouter.ai/api/v1"
    temperature: float = 0.7
    max_tokens: int = 2048
    model: str = "openai/gpt-5.4"
    api_key_env: str = "OPENROUTER_API_KEY"


@dataclass
class CollectionConfig:
    record_video: bool = False
    video_fps: int = 20
    model_frame: Literal["table"] = "table"
    sim: SimConfig = field(default_factory=SimConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    task_name: str = "Place the can in the bin."
    turn_budget: int = 20
    max_retries: int = 2
    stop_on_reward: bool = True
    """If True, end the episode as soon as reward >= 1.0 and give the VLM one
    closing turn. Set False to require the VLM to terminate itself — the episode
    then runs until it emits a text-only turn or the turn budget is exhausted."""
    total_trials: int = 100
    num_workers: int = 1
    output_dir: str = "data/collect"
