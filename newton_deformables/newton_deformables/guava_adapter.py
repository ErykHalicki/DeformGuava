"""Plug the Newton MPM tasks into the existing guava harness.

``install()`` makes ``guava.sim.tasks.make_env(cfg)`` return a ``NewtonRoboEnv`` for tasks named
``newton_*`` and routes the two robosuite/mujoco-specific camera helpers in ``guava.tools.tools``
(RGB-D + intrinsics + base-frame pose, and the base-to-world transform) to the Newton env. Everything
else (``RobotArm``, ``IKPoseSolver``, tools, SAM3 perception, video recording) runs unchanged.
"""
from __future__ import annotations

from .env import NewtonRoboEnv, make_newton_env
from .tasks import TASKS

_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    import sys
    import types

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

    orig_make_env = gtasks.make_env
    orig_capture = gtools._capture_with_depth
    orig_base = gtools._get_base_to_world

    def make_env(cfg):
        if cfg.task in TASKS:
            return make_newton_env(cfg.task, cfg)
        return orig_make_env(cfg)

    def capture_with_depth(env):
        if isinstance(env, NewtonRoboEnv):
            return env.capture_with_depth()
        return orig_capture(env)

    def base_to_world(env):
        if isinstance(env, NewtonRoboEnv):
            return env.base_to_world()
        return orig_base(env)

    gtasks.make_env = make_env
    gtools._capture_with_depth = capture_with_depth
    gtools._get_base_to_world = base_to_world
    _installed = True
