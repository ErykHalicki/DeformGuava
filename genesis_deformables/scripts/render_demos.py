"""Run each scripted DaXBench-style demo on the Genesis scene and record videos + scores.

    PYOPENGL_PLATFORM=egl python scripts/render_demos.py --out outputs --tasks genesis_push_rope
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import imageio.v2 as imageio

from genesis_deformables import demos
from genesis_deformables.env import make_genesis_env
from genesis_deformables.scripted import Scripted
from genesis_deformables.tasks import TASKS

DEFAULT_SEEDS = {"genesis_whip_rope": 1}
VIEWS = {"closeup": "taskview"}


def render_task(name: str, seed: int, out: Path, size: tuple[int, int], fps: int = 20):
    env = make_genesis_env(name, camera_width=size[0], camera_height=size[1])
    env.reset(seed=seed)
    writers = {k: imageio.get_writer(str(out / f"{name}_{k}.mp4"), fps=fps, codec="libx264", pixelformat="yuv420p",
                                     macro_block_size=2, quality=8) for k in VIEWS}

    render_s = [0.0]

    def grab():
        t = time.time()
        for k, cam in VIEWS.items():
            writers[k].append_data(env.capture(cam))
        render_s[0] += time.time() - t

    grab()
    t0 = time.time()
    demos.DEMOS[name](Scripted(env, on_step=grab))
    for _ in range(fps):
        env.step(env.build_action(env._current_joints))
        grab()
    for w in writers.values():
        w.close()
    score = env.rob.score()
    info = {
        "task": name,
        "daxbench_task": env.task.daxbench_name,
        "instruction": env.task.instruction,
        "seed": seed,
        "control_steps": env._sim_steps,
        "sim_seconds": env.scene.sim_time,
        "wall_seconds": time.time() - t0,
        "score": score,
        "reward": env.rob.reward(),
    }
    info["render_seconds"] = render_s[0]
    info["realtime_factor"] = info["sim_seconds"] / info["wall_seconds"]
    info["sim_only_realtime_factor"] = info["sim_seconds"] / (info["wall_seconds"] - render_s[0])
    (out / f"{name}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: info[k] for k in ("task", "control_steps", "wall_seconds", "render_seconds", "realtime_factor",
                                           "sim_only_realtime_factor", "reward")}),
          score["checks"], flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if len(args.tasks) > 1:
        for name in args.tasks:
            subprocess.run([sys.executable, __file__, "--out", args.out, "--tasks", name, "--width", str(args.width),
                            "--height", str(args.height)], check=False)
        return
    for name in args.tasks:
        render_task(name, DEFAULT_SEEDS.get(name, 0), out, (args.width, args.height))


if __name__ == "__main__":
    main()
