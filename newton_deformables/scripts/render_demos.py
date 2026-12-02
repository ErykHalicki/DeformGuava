"""Run each scripted DaXBench-style demo on the Newton MPM scene and record videos + scores.

    CUDA_VISIBLE_DEVICES=1 python scripts/render_demos.py --device cuda:0 --out outputs
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import warp as wp

from newton_deformables import demos
from newton_deformables.env import make_newton_env
from newton_deformables.scripted import Scripted
from newton_deformables.tasks import TASKS

DEFAULT_SEEDS = {"newton_pour_water": 0, "newton_pour_soup": 0, "newton_push_rope": 0, "newton_whip_rope": 1,
                 "newton_fold_cloth_1": 0, "newton_fold_cloth_3": 0, "newton_fold_tshirt": 0}


def render_task(name: str, seed: int, device: str, out: Path, size: tuple[int, int], fps: int = 20):
    wp.config.quiet = True
    env = make_newton_env(name, device=device, camera_width=size[0], camera_height=size[1])
    env.reset(seed=seed)
    cams = {"closeup": env._cameras["taskview"], "frontview": env._cameras["frontview"]}
    writers = {k: imageio.get_writer(str(out / f"{name}_{k}.mp4"), fps=fps, codec="libx264", pixelformat="yuv420p",
                                     macro_block_size=2, quality=8) for k in cams}

    def grab():
        for k, pose in cams.items():
            writers[k].append_data(env.camera.render(pose))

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
        "particles": int(env.scene.model.particle_count),
        "control_steps": env._sim_steps,
        "sim_seconds": env.scene.sim_time,
        "wall_seconds": time.time() - t0,
        "score": score,
        "reward": env.rob.reward(),
    }
    (out / f"{name}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: info[k] for k in ("task", "particles", "control_steps", "wall_seconds", "reward")}),
          score["checks"], flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if len(args.tasks) > 1:
        import subprocess
        import sys
        for name in args.tasks:
            subprocess.run([sys.executable, __file__, "--device", args.device, "--out", args.out, "--tasks", name,
                            "--width", str(args.width), "--height", str(args.height)], check=False)
        return
    for name in args.tasks:
        render_task(name, DEFAULT_SEEDS.get(name, 0), args.device, out, (args.width, args.height))


if __name__ == "__main__":
    main()
