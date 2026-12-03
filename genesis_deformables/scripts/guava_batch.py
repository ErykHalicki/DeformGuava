"""Run guava evaluation trials of one task on the envs of a single batched Genesis scene.

Each trial runs guava's unchanged episode loop (the guava_eval.py wiring) in its own thread on one env; the scene steps
when every running episode has submitted an action or is waiting on a model server (waiting envs hold their last
target). --mode picks how VLM decisions are scheduled (see --help). Outputs use the guava_pool.sh layout
(OUT/<task>/trial_XX/{log.txt,exit,run/...}, trial k uses seed k), so scripts/guava_results.py reads them unchanged,
and trials are claimed by mkdir, so several processes (one per GPU) can share a task's trials.
Tasks that cannot share a scene (IPC cloth) fall back to one guava_eval.py process per trial, B at a time.

    PYOPENGL_PLATFORM=egl python scripts/guava_batch.py --task genesis_separate_ropes --trials 10 --batch 5 \
        --record-video --max-actions 30 --max-decisions 30 --output-dir outputs/guava/batch
"""
from __future__ import annotations

import argparse
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from genesis_deformables.batched import BatchCore, GpuMemSampler, cpu_backend, NotBatchable, batchable
from genesis_deformables.tasks import TASKS
from guava_eval import SFT_PROMPT, add_model_arguments, genesis_state, model_client, task_config

import guava.inference.benchmark_compatible_tasks as compat
import guava.perception.sam3 as sam3
import guava.sim.tasks as gtasks
import requests
from guava.inference import benchmark_engine as tm
from guava.inference.rollout_env import RolloutEngine
from guava.tools.schema import tools_to_prompt

_tl = threading.local()


class _ThreadAudit:
    def __len__(self):
        return len(_tl.audit)

    def append(self, x):
        _tl.audit.append(x)


class _ThreadToolText:
    def __format__(self, spec):
        return format(_tl.tool_text, spec)

    def __str__(self):
        return _tl.tool_text


class _ThreadLog(io.TextIOBase):
    def __init__(self, base):
        self.base = base

    def write(self, s):
        f = getattr(_tl, "log", None)
        if f is not None:
            f.write(s)
            f.flush()
        return self.base.write(s)

    def flush(self):
        self.base.flush()

    def isatty(self):
        return False


def episode(engine, client, mode, index, root, seed):
    """benchmark_compatible_tasks.episode with its parser audit and tool text kept per thread."""
    _tl.audit = []
    if getattr(engine, "table_frame", False):
        from guava.tools.coordinate_frame import model_registry
        _tl.tool_text = tools_to_prompt(model_registry(engine.ctx, engine.registry))
    else:
        _tl.tool_text = tools_to_prompt(engine.registry)
    try:
        return compat.original_episode(engine, client, mode, index, root, seed)
    finally:
        folder = root / mode / f"episode_{index:03d}"
        if folder.exists():
            tm.write(folder / "parser_audit.json", _tl.audit)


class _IORequests:
    def __init__(self, core):
        self.core = core

    def post(self, *a, **k):
        with self.core.io():
            return requests.post(*a, **k)

    def get(self, *a, **k):
        with self.core.io():
            return requests.get(*a, **k)

    def __getattr__(self, name):
        return getattr(requests, name)


def io_client(client, core):
    def create(**kw):
        with core.decision():
            return client.chat.completions.create(**kw)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def protocol(a, seed):
    return {"task": a.task, "model": a.model, "endpoint": a.vlm_url, "camera": a.camera, "prompt": str(a.system_prompt),
            "max_actions": a.max_actions, "max_decisions": a.max_decisions, "seed_base": seed,
            "initial_settle_steps": a.settle, "frame": "table-aligned", "parser": "first-call-compatibility-audited",
            "perception": "sam3", "grasp": "pca", "temperature": "provider default" if a.provider else 0,
            "reasoning_effort": a.reasoning_effort, "pin_provider": a.pin_provider, "max_tokens": 8192,
            "batched": {"batch": a.batch, "mode": a.mode}}


def claim(task_dir: Path, k: int) -> Path | None:
    d = task_dir / f"trial_{k:02d}"
    try:
        d.mkdir(parents=True)
    except FileExistsError:
        return None
    return d


def run_batched(a, trials, task_dir: Path):
    prompt = a.system_prompt.read_text()
    cfg = task_config(a.task, a.camera, a.size, a.sam3_url, a.video_size)
    tag = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    effective = task_dir / f"batch_{tag}_effective-config.yaml"
    effective.write_text(yaml.safe_dump(cfg, sort_keys=False))

    client = None if a.oracle else model_client(a)

    B = min(a.batch, len(trials))
    mem = GpuMemSampler()
    t = time.time()
    core = BatchCore(a.task, trials[:B], cameras=[a.camera], cam_size=(a.size, a.size),
                     pause_while_thinking=a.mode == "exact", lockstep=a.mode == "lockstep", layout_seeds=trials,
                     video_size=a.video_size)
    build_s = time.time() - t

    tm.decision = compat.compatible
    tm.observation = compat.observation
    tm.state = genesis_state
    compat.audit, compat.tool_text = _ThreadAudit(), _ThreadToolText()
    sam3.requests = _IORequests(core)
    envs = iter(core.envs)

    def make_env(cfg_sim):
        env = next(envs)
        env.cfg = cfg_sim
        env.set_camera(cfg_sim.camera)
        return env

    orig_make_env, gtasks.make_env = gtasks.make_env, make_env
    try:
        engines = []
        for _ in range(B):
            engine = RolloutEngine(effective, system_prompt=prompt, camera_name=a.camera)
            engine.record_video, engine.video_fps = a.record_video, a.video_fps
            engine.model_name = a.model
            engine.initial_settle_steps = a.settle
            engine.max_actions, engine.max_decisions = a.max_actions, a.max_decisions
            engine.table_frame = True
            engine.cfg.stop_on_reward = False
            engines.append(engine)
    finally:
        gtasks.make_env = orig_make_env
    if a.oracle:
        from genesis_deformables.oracle import OracleClient

    def trial_job(k):
        def job(env):
            d = claim(task_dir, k)
            if d is None:
                return None
            code = 1
            with open(d / "log.txt", "w") as log:
                _tl.log = log
                try:
                    print(f"{time.strftime('%T')} batched env {env.i} trial {k} seed {k}", flush=True)
                    root = d / "run"
                    root.mkdir()
                    (root / "prompt_full.txt").write_text(prompt)
                    (root / "effective-config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
                    tm.write(root / "protocol.json", protocol(a, k))
                    t0 = time.time()
                    engine = engines[env.i]
                    vlm = io_client(OracleClient(engine, a.task, a.model) if a.oracle else client, core)
                    r = episode(engine, vlm, "full", 0, root, k)
                    r["wall_seconds"] = time.time() - t0
                    r["batch_env"] = env.i
                    tm.write(root / "summary.json", [r])
                    print(json.dumps({"task": a.task, "trial": k, "success": r["success"],
                                      "end_reason": r["end_reason"]}), flush=True)
                    code = 0
                except BaseException:
                    traceback.print_exc()
                finally:
                    _tl.log = None
                    (d / "exit").write_text(f"{code}\n")
            return code
        return job

    t = time.time()
    codes = core.run([trial_job(k) for k in trials])
    wall = time.time() - t
    sim = core.steps * core.scene.CONTROL_DT
    stats = {"task": a.task, "trials": trials, "batch": B, "mode": a.mode, "decision_rounds": core.decision_rounds,
             "build_seconds": build_s, "wall_seconds": wall, "scene_steps": core.steps,
             "step_seconds": core.step_seconds, "scene_sim_seconds": sim,
             "env_sim_seconds_upper_bound": sim * B, "gpu_peak_mib": mem.stop(), "exit_codes": [c if isinstance(c, int) or c is None else repr(c)
                                                                     for c in codes]}
    tm.write(task_dir / f"batch_{tag}.json", stats)
    print(json.dumps(stats), flush=True)


def run_pool(a, trials, task_dir: Path, cores=None):
    """One guava_eval.py process per trial. With cores, each runs on the Genesis CPU backend pinned to a free core."""
    here = Path(__file__).resolve().parent
    free = queue.Queue()
    for c in cores or ():
        free.put(c)
    passthrough = ["--model", a.model, "--sam3-url", a.sam3_url, "--system-prompt",
                   str(a.system_prompt), "--camera", a.camera, "--size", str(a.size), "--max-actions",
                   str(a.max_actions), "--max-decisions", str(a.max_decisions), "--settle", str(a.settle),
                   "--video-fps", str(a.video_fps)] + (["--record-video"] if a.record_video else []) + \
        (["--oracle"] if a.oracle else []) + (["--video-size", str(a.video_size)] if a.video_size else []) + \
        [x for flag, v in (("--vlm-url", a.vlm_url), ("--provider", a.provider), ("--api-key-env", a.api_key_env),
                                    ("--reasoning-effort", a.reasoning_effort), ("--pin-provider", a.pin_provider)) if v
         for x in (flag, v)]

    def one(k):
        d = claim(task_dir, k)
        if d is None:
            return
        cmd = [sys.executable, "-u", str(here / "guava_eval.py"), "--task", a.task, "--episodes", "1",
               "--seed-base", str(k), "--output-dir", str(d / "run")] + passthrough
        env = dict(os.environ, GENESIS_BACKEND="cpu") if a.cpu or cores else None
        core = free.get() if cores else None
        if core is not None:
            cmd = ["taskset", "-c", str(core)] + cmd
            env["OMP_NUM_THREADS"] = "1"
        try:
            with open(d / "log.txt", "w") as log:
                p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=here.parent, env=env)
        finally:
            if core is not None:
                free.put(core)
        (d / "exit").write_text(f"{p.returncode}\n")
        print(f"{time.strftime('%T')} {a.task} trial {k} exit {p.returncode}", flush=True)

    n = a.pool_procs or a.batch
    if cores:
        n = min(a.batch if batchable(a.task) else n, len(cores))
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(one, trials))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--trial-start", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--mode", default="lockstep", choices=("lockstep", "free", "exact"),
                    help="lockstep: decisions of all running episodes go to the VLM together (an episode waiting for "
                         "the others holds still); free: each episode asks the VLM as soon as it is ready and holds "
                         "while waiting; exact: the scene only steps while no episode waits on a server, which "
                         "reproduces single-env timelines but sends decisions one at a time")
    ap.add_argument("--pool-procs", type=int, default=None,
                    help="concurrent guava_eval.py processes for tasks that cannot batch (default: --batch)")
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
    ap.add_argument("--cpu", action="store_true", help="Genesis CPU backend (for logic tests)")
    ap.add_argument("--cpu-worlds", action="store_true",
                    help="one guava_eval.py process per trial on the Genesis CPU backend, each pinned to its own core "
                         "of this process's affinity, --batch at a time (--pool-procs for tasks that cannot batch); "
                         "cameras still render on the visible GPU. Tasks with particles run as without it")
    a = ap.parse_args()
    if a.cpu:
        cpu_backend(a.task)
    task_dir = a.output_dir / a.task
    task_dir.mkdir(parents=True, exist_ok=True)
    trials = [k for k in range(a.trial_start, a.trial_start + a.trials) if not (task_dir / f"trial_{k:02d}").exists()]
    if not trials:
        print("nothing to run: every trial directory exists")
        return
    sys.stdout, sys.stderr = _ThreadLog(sys.stdout), _ThreadLog(sys.stderr)
    if a.cpu_worlds and not TASKS[a.task].particles:
        cores = sorted(os.sched_getaffinity(0))
        print(f"{a.task}: one CPU world per trial on cores {cores}", flush=True)
        return run_pool(a, trials, task_dir, cores)
    if not batchable(a.task):
        print(f"{a.task} cannot share a batched scene; running one guava_eval.py process per trial, "
              f"{a.pool_procs or a.batch} at a time", flush=True)
        return run_pool(a, trials, task_dir)
    try:
        run_batched(a, trials, task_dir)
    except NotBatchable as e:
        print(f"{e}; running one guava_eval.py process per trial, {a.pool_procs or a.batch} at a time", flush=True)
        run_pool(a, trials, task_dir)


if __name__ == "__main__":
    main()
