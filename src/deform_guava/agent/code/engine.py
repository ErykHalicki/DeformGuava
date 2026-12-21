"""The code harness's counterpart of ``RolloutEngine``: the env (built the same way, on the task's own rig or on
``rig``), the cameras the model sees, the segmenter behind ``locate`` and ``segment``, and the episode settings."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

from deform_guava.agent.code.arm import CodeOptions
from deform_guava.agent.code.prompt import system_prompt as default_prompt
from deform_guava.agent.engine.rollout_env import eval_env, load_eval_config


class CodeEngine:
    """Built once per env and reused across its episodes. ``cameras`` must be cameras of the env (in a batched scene,
    ones its core renders); the first is the configured one. ``idle`` is entered while the episode thread waits on
    the sandbox, so a batched scene steps its other episodes meanwhile."""

    OPTIONS = CodeOptions()

    def __init__(self, task_config: str | Path | dict, cameras: list[str], system_prompt: str | None = None, env=None,
                 opts: CodeOptions = OPTIONS, idle=nullcontext, rig: str | None = None):
        from deform_guava.agent.perception import get_position_solver

        self.cfg = load_eval_config(task_config)
        self.opts = opts
        self.system_prompt = default_prompt(opts) if system_prompt is None else system_prompt
        self.env = eval_env(self.cfg, rig=rig, env=env)
        self.cameras = list(cameras)
        self.segmenter = get_position_solver(self.cfg.robot) if self.cfg.robot.sam3_url else None
        self.idle = idle
        self.record_video, self.video_fps = False, 20
        self.model_name = None
        self.initial_settle_steps = 0
        self.max_actions = self.max_decisions = 25
