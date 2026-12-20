"""Run evaluation episodes of one Genesis task with the guava prompt, parser, tools, SAM3 perception and table frame.

Needs a model server on :8000 (deform_guava.serve.vlm or vLLM), or --provider for a hosted model, and SAM3 on :8114.

    PYOPENGL_PLATFORM=egl python -m deform_guava.eval.run --task genesis_separate_ropes --episodes 3 --output-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import yaml

from deform_guava import REPO
from deform_guava.agent.engine.episode import MAX_TOKENS, run_episode, write
from deform_guava.agent.engine.rollout_env import RolloutEngine
from deform_guava.eval.models import add_model_arguments, model_client
from deform_guava.sim.tasks import TASKS

SFT_PROMPT = REPO / "configs/prompts/finetuned_think.txt"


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
        "robot": {"sam3_url": sam3_url, "sam3_debug": False, "bbox_debug": False, "grasp_steps_per_iter": 2},
    }


def add_eval_arguments(ap):
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    add_model_arguments(ap)
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--system-prompt", type=Path, default=SFT_PROMPT)
    ap.add_argument("--camera", default="frontview")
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


def protocol(a, seed_base, **extra):
    return {"task": a.task, "model": a.model, "endpoint": a.vlm_url, "camera": a.camera, "backdrop": a.backdrop,
            "prompt": str(a.system_prompt),
            "max_actions": a.max_actions, "max_decisions": a.max_decisions, "seed_base": seed_base,
            "initial_settle_steps": a.settle, "frame": "table-aligned", "parser": "first-call-compatibility-audited",
            "perception": "sam3", "grasp": "pca", "temperature": "provider default" if a.provider else 0,
            "reasoning_effort": a.reasoning_effort, "pin_provider": a.pin_provider, "native_tools": a.native_tools,
            "sampling": a.sampling, "max_tokens": MAX_TOKENS, **extra}


def make_engine(a, cfg: dict, prompt: str, env=None) -> RolloutEngine:
    engine = RolloutEngine(cfg, system_prompt=prompt, env=env)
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
    client = None if a.oracle else model_client(a)

    root = a.output_dir
    root.mkdir(parents=True, exist_ok=False)
    prompt = a.system_prompt.read_text()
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
        r = run_episode(engine, client, i, root, a.seed_base + i)
        r["wall_seconds"] = time.time() - t
        results.append(r)
        write(root / "summary.json", results)
    print(json.dumps({"task": a.task, "success": sum(r["success"] for r in results), "episodes": len(results),
                      "end_reasons": [r["end_reason"] for r in results]}), flush=True)


if __name__ == "__main__":
    main()
