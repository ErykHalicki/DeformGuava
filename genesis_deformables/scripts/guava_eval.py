"""Run guava's benchmark episode loop (same prompt, parser, tools, SAM3 perception, table frame) on Genesis tasks.

Needs a model server on :8000 (scripts/vlm_server.py or vLLM) and SAM3 on :8114 (scripts/sam3_server_v100.py).

    PYOPENGL_PLATFORM=egl python scripts/guava_eval.py --task genesis_push_rope --episodes 3 --output-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from genesis_deformables import guava_adapter
from genesis_deformables.tasks import TASKS

guava_adapter.install()

import guava.inference.benchmark_compatible_tasks as compat
from guava.inference import benchmark_engine as tm
from guava.inference.rollout_env import RolloutEngine
from guava.tools.tools import _gripper_state_text

ROOT = Path(tm.ROOT)
SFT_PROMPT = ROOT / "configs/prompts/sft_v13b_short.txt"


def genesis_state(engine):
    score = engine.env.rob.score()
    return {"held": None, "objects": {}, "success": score["success"], "scorer_audit": score,
            "gripper": _gripper_state_text(engine.ctx)}


def task_config(task_name: str, camera: str, size: int, sam3_url: str) -> dict:
    task = TASKS[task_name]()
    names = task.object_names() if hasattr(task, "object_names") else {}
    return {
        "task_name": task.instruction,
        "stop_on_reward": False,
        "grasp": "pca",
        "sim": {"task": task_name, "motion_speed": 1.0, "visualize": False, "perception": "sam3", "grasp": "pca",
                "camera_views": [camera], "camera": {"name": camera, "width": size, "height": size},
                "object_aliases": {v: v for v in names.values()},
                "randomize": {"colors": False, "lighting": False, "seed": None}},
        "robot": {"sam3_url": sam3_url, "sam3_debug": False, "bbox_debug": False},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--model", default="AIcell/guava-v13b-qwen3.5-4b")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--system-prompt", type=Path, default=SFT_PROMPT)
    ap.add_argument("--camera", default="frontview")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--max-actions", type=int, default=25)
    ap.add_argument("--max-decisions", type=int, default=25)
    ap.add_argument("--settle", type=int, default=20)
    ap.add_argument("--record-video", action="store_true")
    ap.add_argument("--video-fps", type=int, default=20)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()

    tm.decision = compat.compatible
    tm.observation = compat.observation
    tm.run_episode = compat.episode
    tm.state = genesis_state

    root = a.output_dir
    root.mkdir(parents=True, exist_ok=False)
    prompt = a.system_prompt.read_text()
    (root / "prompt_full.txt").write_text(prompt)
    cfg = task_config(a.task, a.camera, a.size, a.sam3_url)
    effective = root / "effective-config.yaml"
    effective.write_text(yaml.safe_dump(cfg, sort_keys=False))
    tm.write(root / "protocol.json", {"task": a.task, "model": a.model, "endpoint": a.vlm_url, "camera": a.camera,
                                      "prompt": str(a.system_prompt), "max_actions": a.max_actions,
                                      "max_decisions": a.max_decisions, "seed_base": a.seed_base,
                                      "initial_settle_steps": a.settle, "frame": "table-aligned",
                                      "parser": "first-call-compatibility-audited", "perception": "sam3",
                                      "grasp": "pca", "temperature": 0, "max_tokens": 8192})

    from openai import OpenAI
    client = OpenAI(base_url=a.vlm_url, api_key="EMPTY", timeout=900, max_retries=1)
    if a.model not in [m.id for m in client.models.list().data]:
        raise ValueError("Requested model is not served")
    engine = RolloutEngine(effective, system_prompt=prompt, camera_name=a.camera)
    engine.record_video, engine.video_fps = a.record_video, a.video_fps
    engine.model_name = a.model
    engine.initial_settle_steps = a.settle
    engine.max_actions, engine.max_decisions = a.max_actions, a.max_decisions
    engine.table_frame = True
    engine.cfg.stop_on_reward = False
    results = []
    for i in range(a.episodes):
        t = time.time()
        r = tm.run_episode(engine, client, "full", i, root, a.seed_base + i)
        r["wall_seconds"] = time.time() - t
        results.append(r)
        tm.write(root / "summary.json", results)
    print(json.dumps({"task": a.task, "success": sum(r["success"] for r in results), "episodes": len(results),
                      "end_reasons": [r["end_reason"] for r in results]}), flush=True)


if __name__ == "__main__":
    main()
