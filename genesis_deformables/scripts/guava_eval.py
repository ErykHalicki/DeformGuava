"""Run guava's benchmark episode loop (same prompt, parser, tools, SAM3 perception, table frame) on Genesis tasks.

Needs a model server on :8000 (scripts/vlm_server.py or vLLM) and SAM3 on :8114 (scripts/sam3_server_v100.py).

    PYOPENGL_PLATFORM=egl python scripts/guava_eval.py --task genesis_push_rope --episodes 3 --output-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import yaml

from genesis_deformables import guava_adapter
from genesis_deformables.tasks import TASKS

guava_adapter.install()

_get_writer = imageio.get_writer


def _fragmented_writer(*a, **k):
    if k.get("format") == "FFMPEG":
        k.setdefault("output_params", ["-movflags", "frag_keyframe+empty_moov+default_base_moof"])
    return _get_writer(*a, **k)


imageio.get_writer = _fragmented_writer
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

import guava.inference.benchmark_compatible_tasks as compat
from guava.inference import benchmark_engine as tm
from guava.inference.rollout_env import RolloutEngine
from guava.llm.provider_settings import DEFAULTS
from guava.tools.tools import _gripper_state_text

ROOT = Path(tm.ROOT)
SFT_PROMPT = ROOT / "configs/prompts/sft_v13b_short.txt"
PROVIDERS = {k: v for k, v in DEFAULTS.items() if k != "nvidia"}


def genesis_state(engine):
    score = engine.env.rob.score()
    return {"held": None, "objects": {}, "success": score["success"], "scorer_audit": score,
            "gripper": _gripper_state_text(engine.ctx)}


def task_config(task_name: str, camera: str, size: int, sam3_url: str, video_size: int | None = None) -> dict:
    task = TASKS[task_name]()
    names = task.object_names() if hasattr(task, "object_names") else {}
    return {
        "task_name": task.instruction,
        "stop_on_reward": False,
        "grasp": "pca",
        "sim": {"task": task_name, "motion_speed": 1.0, "visualize": False, "perception": "sam3", "grasp": "pca",
                "camera_views": [camera], "camera": {"name": camera, "width": size, "height": size,
                                                                      "video_size": video_size},
                "object_aliases": {v: v for v in names.values()},
                "randomize": {"colors": False, "lighting": False, "seed": None}},
        "robot": {"sam3_url": sam3_url, "sam3_debug": False, "bbox_debug": False, "grasp_steps_per_iter": 2},
    }


def cache_breakpoint(messages: list[dict]) -> list[dict]:
    """Mark the end of the prompt for OpenRouter prompt caching: the next call repeats this whole prompt and appends
    the reply and a new observation, so it reads everything up to here from the cache."""
    *head, last = messages
    parts = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
    return [*head, {**last, "content": [*parts[:-1], {**parts[-1], "cache_control": {"type": "ephemeral"}}]}]


class Retrying:
    """Repeats a hosted completion that failed or came back unusable; nothing is executed between attempts."""

    def __init__(self, client, tries=3, cache=False):
        self.client, self.tries, self.cache = client, tries, cache
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kw):
        if self.cache:
            kw["messages"] = cache_breakpoint(kw["messages"])
        for attempt in range(self.tries):
            try:
                return self.client.chat.completions.create(**kw)
            except Exception as e:
                if attempt == self.tries - 1:
                    raise
                print(f"[vlm] {type(e).__name__}: {e}; retry {attempt + 1}", flush=True)
                time.sleep(5 * (attempt + 1))


def add_model_arguments(ap):
    ap.add_argument("--model", default="AIcell/guava-v13b-qwen3.5-4b")
    ap.add_argument("--vlm-url", default=None, help="OpenAI-compatible endpoint (default: the local server, or the "
                                                    "provider's endpoint)")
    ap.add_argument("--provider", default=None, choices=sorted(PROVIDERS),
                    help="hosted general-purpose model through guava's RemoteEvalClient instead of a guava checkpoint")
    ap.add_argument("--api-key-env", default=None, help="environment variable holding the endpoint's API key")
    ap.add_argument("--reasoning-effort", default=None, choices=["minimal", "low", "medium", "high"],
                    help="hosted model's native reasoning effort (default: the provider's)")
    ap.add_argument("--pin-provider", default=None,
                    help="OpenRouter provider to route every call to, without fallbacks, so calls share one prompt "
                         "cache (e.g. google-vertex/global)")


def openrouter_options(client, effort=None, pin=None):
    """Request the given native reasoning effort and provider, and save the serving provider and its reasoning
    summary as the response audit, kept in responses.json but never added to the model's context."""
    complete = client.provider.complete
    extra = {**({"reasoning": {"effort": effort}} if effort else {}),
             **({"provider": {"order": [pin], "allow_fallbacks": False}} if pin else {})}

    def complete_and_keep(messages, **kw):
        data = complete(messages, **extra, **kw)
        reasoning = data["choices"][0]["message"].get("reasoning")
        data["response_audit"] = {**(data.get("response_audit") or {}), "provider": data.get("provider"),
                                  **({"reasoning": reasoning} if reasoning else {})}
        return data

    client.provider.complete = complete_and_keep
    return client


def model_client(a):
    if a.provider:
        from guava.inference.remote_eval_client import RemoteEvalClient
        a.vlm_url = a.vlm_url or PROVIDERS[a.provider][0]
        client = RemoteEvalClient(a.provider, a.model, a.vlm_url, a.api_key_env)
        if a.provider == "openrouter":
            openrouter_options(client, a.reasoning_effort, a.pin_provider)
        return Retrying(client, cache=a.provider == "openrouter")
    from openai import OpenAI
    a.vlm_url = a.vlm_url or "http://127.0.0.1:8000/v1"
    key = os.environ.get(a.api_key_env, "") if a.api_key_env else "EMPTY"
    if not key:
        raise RuntimeError(f"{a.api_key_env} is missing")
    client = OpenAI(base_url=a.vlm_url, api_key=key, timeout=3600, max_retries=1)
    if a.model not in [m.id for m in client.models.list().data]:
        raise ValueError("Requested model is not served")
    return client


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=0)
    add_model_arguments(ap)
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--system-prompt", type=Path, default=SFT_PROMPT)
    ap.add_argument("--camera", default="frontview")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--max-actions", type=int, default=25)
    ap.add_argument("--max-decisions", type=int, default=25)
    ap.add_argument("--settle", type=int, default=20)
    ap.add_argument("--record-video", action="store_true")
    ap.add_argument("--video-fps", type=int, default=20)
    ap.add_argument("--video-size", type=int, default=None)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--oracle", action="store_true", help="replace the model with genesis_deformables.oracle plans")
    a = ap.parse_args()
    client = None if a.oracle else model_client(a)

    tm.decision = compat.compatible
    tm.observation = compat.observation
    tm.run_episode = compat.episode
    tm.state = genesis_state

    root = a.output_dir
    root.mkdir(parents=True, exist_ok=False)
    prompt = a.system_prompt.read_text()
    (root / "prompt_full.txt").write_text(prompt)
    cfg = task_config(a.task, a.camera, a.size, a.sam3_url, a.video_size)
    effective = root / "effective-config.yaml"
    effective.write_text(yaml.safe_dump(cfg, sort_keys=False))
    tm.write(root / "protocol.json", {"task": a.task, "model": a.model, "endpoint": a.vlm_url, "camera": a.camera,
                                      "prompt": str(a.system_prompt), "max_actions": a.max_actions,
                                      "max_decisions": a.max_decisions, "seed_base": a.seed_base,
                                      "initial_settle_steps": a.settle, "frame": "table-aligned",
                                      "parser": "first-call-compatibility-audited", "perception": "sam3",
                                      "grasp": "pca", "temperature": "provider default" if a.provider else 0,
                                      "reasoning_effort": a.reasoning_effort, "pin_provider": a.pin_provider,
                                      "max_tokens": 8192})

    engine = RolloutEngine(effective, system_prompt=prompt, camera_name=a.camera)
    if a.oracle:
        from genesis_deformables.oracle import OracleClient
        client = OracleClient(engine, a.task, a.model)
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
