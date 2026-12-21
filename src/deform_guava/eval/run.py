"""Run evaluation episodes of one Genesis task through one of two harnesses (--harness):

- guava: the guava prompt, tool-call parser, tools, SAM3 perception and table frame, on the Franka rig it was built
  for;
- code: the model writes Python against every arm of the task's own rig (deform_guava.agent.code), with the
  configured camera and the rig's wrist cameras.

Needs a model server on :8000 (deform_guava.serve.vlm or vLLM), or --provider for a hosted model, and SAM3 on :8114
(the code harness runs without it with --sam3-url none).

    PYOPENGL_PLATFORM=egl python -m deform_guava.eval.run --task genesis_separate_ropes --episodes 3 --output-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import yaml

from deform_guava import REPO
from deform_guava.agent.code.engine import CodeEngine
from deform_guava.agent.code.episode import run_code_episode
from deform_guava.agent.code.prompt import system_prompt as code_prompt
from deform_guava.agent.engine.episode import MAX_TOKENS, run_episode, write
from deform_guava.agent.engine.rollout_env import RolloutEngine
from deform_guava.agent.robot.arm import RobotArm
from deform_guava.eval.models import add_model_arguments, model_client
from deform_guava.sim.camera import MountedCamera
from deform_guava.sim.env import task_cameras
from deform_guava.sim.rig import RIGS
from deform_guava.sim.tasks import TASKS, make_task

SFT_PROMPT = REPO / "configs/prompts/finetuned_think.txt"
EPISODES = {"guava": run_episode, "code": run_code_episode}


def task_config(task_name: str, camera: str = "frontview", size: int = 512, sam3_url: str = "http://127.0.0.1:8114",
                video_size: int | None = None, backdrop: str = "auto") -> dict:
    task = TASKS[task_name]()
    names = task.object_names() if hasattr(task, "object_names") else {}
    return {
        "task_name": task.instruction,
        "stop_on_reward": False,
        "sim": {"task": task_name, "motion_speed": 1.0,
                "camera": {"name": camera, "width": size, "height": size, "video_size": video_size},
                "object_aliases": {v: v for v in names.values()}, "backdrop": backdrop},
        "robot": {"sam3_url": None if sam3_url == "none" else sam3_url, "sam3_debug": False, "bbox_debug": False,
                  "grasp_steps_per_iter": 2},
    }


def add_eval_arguments(ap):
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--harness", default="guava", choices=sorted(EPISODES),
                    help="guava: tool calls on the Franka rig; code: Python against every arm of the task's rig")
    add_model_arguments(ap)
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114",
                    help="SAM3 server; none runs the code harness without segment/locate")
    ap.add_argument("--system-prompt", type=Path, default=None,
                    help="system prompt file (default: the guava SFT prompt, or the code harness's own)")
    ap.add_argument("--rig", default=None, choices=sorted(RIGS),
                    help="code harness: the rig to run on (default: the task's own); guava runs on franka")
    ap.add_argument("--camera", default="frontview")
    ap.add_argument("--cameras", nargs="+", default=None,
                    help="code harness: the cameras the model sees (default: --camera and the rig's wrist cameras)")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--backdrop", default="auto",
                    help="HDRI behind the scene: auto (one per seed), the start of an HDRI file name (MR_INT-004),"
                         " a .hdr path, or none")
    ap.add_argument("--max-actions", type=int, default=25)
    ap.add_argument("--max-decisions", type=int, default=25)
    ap.add_argument("--settle", type=int, default=20)
    ap.add_argument("--record-video", action="store_true")
    ap.add_argument("--video-fps", type=int, default=20)
    ap.add_argument("--video-size", type=int, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--oracle", action="store_true", help="replace the model with deform_guava.demos.oracle plans")


def check_arguments(a):
    if a.harness == "code" and (a.oracle or a.native_tools):
        raise SystemExit("--oracle and --native-tools belong to the guava harness")
    if a.harness == "guava" and (a.cameras or a.rig):
        raise SystemExit("--cameras and --rig belong to the code harness")


def rig_of(a) -> str | None:
    """The rig a harness runs on: guava's single Franka, or for the code harness --rig (the task's own when None)."""
    return RobotArm.RIG if a.harness == "guava" else a.rig


def system_prompt(a) -> str:
    if a.system_prompt is not None:
        return a.system_prompt.read_text()
    return SFT_PROMPT.read_text() if a.harness == "guava" else code_prompt(CodeEngine.OPTIONS)


def cameras(a) -> list[str]:
    """The cameras an engine renders: the configured one, and for the code harness the rig's wrist cameras (or
    --cameras)."""
    if a.harness == "guava":
        return [a.camera]
    if a.cameras:
        return list(a.cameras)
    mounted = [n for n, c in task_cameras(make_task(a.task, rig_of(a))).items() if isinstance(c, MountedCamera)]
    return [a.camera] + [n for n in mounted if n != a.camera]


def protocol(a, seed_base, **extra):
    guava = a.harness == "guava"
    return {"task": a.task, "rig": make_task(a.task, rig_of(a)).rig, "harness": a.harness, "model": a.model, "endpoint": a.vlm_url, "camera": a.camera,
            "cameras": cameras(a), "backdrop": a.backdrop,
            "prompt": str(a.system_prompt or (SFT_PROMPT if guava else "code harness default")),
            "max_actions": a.max_actions, "max_decisions": a.max_decisions, "seed_base": seed_base,
            "initial_settle_steps": a.settle, "frame": "table-aligned" if guava else "arm-base",
            "parser": "first-call-compatibility-audited" if guava else "first-python-block",
            "perception": "sam3" if a.sam3_url != "none" else None, "grasp": "pca" if guava else None,
            "temperature": "provider default" if a.provider else 0,
            "reasoning_effort": a.reasoning_effort, "pin_provider": a.pin_provider, "native_tools": a.native_tools,
            "sampling": a.sampling, "max_tokens": MAX_TOKENS, **extra}


def make_engine(a, cfg: dict, prompt: str, env=None, idle=nullcontext) -> RolloutEngine | CodeEngine:
    if a.harness == "guava":
        engine = RolloutEngine(cfg, system_prompt=prompt, env=env)
    else:
        engine = CodeEngine(cfg, cameras(a), system_prompt=prompt, env=env, idle=idle, rig=a.rig)
    engine.record_video, engine.video_fps = a.record_video, a.video_fps
    engine.model_name = a.model
    engine.initial_settle_steps = a.settle
    engine.max_actions, engine.max_decisions = a.max_actions, a.max_decisions
    return engine


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=0)
    add_eval_arguments(ap)
    a = ap.parse_args()
    check_arguments(a)
    client = None if a.oracle else model_client(a)

    root = a.output_dir
    root.mkdir(parents=True, exist_ok=False)
    prompt = system_prompt(a)
    (root / "prompt_full.txt").write_text(prompt)
    cfg = task_config(a.task, a.camera, a.size, a.sam3_url, a.video_size, a.backdrop)
    (root / "effective-config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    write(root / "protocol.json", protocol(a, a.seed_base))

    engine = make_engine(a, cfg, prompt)
    if a.oracle:
        from deform_guava.demos.oracle import OracleClient
        client = OracleClient(engine, a.task, a.model)
    results = []
    for i in range(a.episodes):
        t = time.time()
        r = EPISODES[a.harness](engine, client, i, root, a.seed_base + i)
        r["wall_seconds"] = time.time() - t
        results.append(r)
        write(root / "summary.json", results)
    print(json.dumps({"task": a.task, "success": sum(r["success"] for r in results), "episodes": len(results),
                      "end_reasons": [r["end_reason"] for r in results]}), flush=True)


if __name__ == "__main__":
    main()
