"""Plug the Genesis deformable tasks into the guava harness.

``install()`` makes ``guava.sim.tasks.make_env(cfg)`` return a ``GenesisRoboEnv`` for tasks named ``genesis_*`` and
routes the robosuite/mujoco-specific helpers in ``guava.tools.tools`` (RGB-D capture with intrinsics and base-frame
pose, base-to-world transform) to the Genesis env. ``RobotArm``, the IK solver, the tools, SAM3 perception and video
recording run unchanged.
"""
from __future__ import annotations

import sys
import types

from .env import GenesisRoboEnv, make_genesis_env
from .tasks import TASKS

_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    try:
        import guava.sim.tasks as gtasks
    except ImportError:
        gtasks = types.ModuleType("guava.sim.tasks")
        gtasks.TASKS = {}

        def _no_robosuite(cfg):
            raise KeyError(f"Unknown task {cfg.task!r}; robosuite is not installed, available: {list(TASKS)}")

        gtasks.make_env = _no_robosuite
        sys.modules["guava.sim.tasks"] = gtasks
        import guava.sim
        guava.sim.tasks = gtasks
    import guava.tools.tools as gtools

    orig_make_env, orig_capture, orig_base = gtasks.make_env, gtools._capture_with_depth, gtools._get_base_to_world

    def make_env(cfg):
        if cfg.task in TASKS:
            env = make_genesis_env(cfg.task, cfg=cfg, camera_width=cfg.camera.width, camera_height=cfg.camera.height,
                                    video_size=cfg.camera.video_size)
            env.set_camera(cfg.camera)
            return env
        return orig_make_env(cfg)

    def capture_with_depth(env):
        return env.capture_with_depth() if isinstance(env, GenesisRoboEnv) else orig_capture(env)

    def base_to_world(env):
        return env.base_to_world() if isinstance(env, GenesisRoboEnv) else orig_base(env)

    gtasks.make_env = make_env
    gtools._capture_with_depth = capture_with_depth
    gtools._get_base_to_world = base_to_world
    _installed = True
