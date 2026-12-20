"""Run each task's scripted demo on the Genesis scene and record videos + scores.

    PYOPENGL_PLATFORM=egl python scripts/render_demos.py --tasks genesis_separate_ropes
    PYOPENGL_PLATFORM=egl python scripts/render_demos.py --tasks genesis_separate_ropes --wrist right
    PYOPENGL_PLATFORM=egl python scripts/render_demos.py --tasks genesis_wrap_post --rig bimanual_yam --seed 3

``--rig`` runs the tasks on another rig than their own (``rig.RIGS``). ``--wrist right|bottom`` tiles the robot's link-mounted cameras beside or under each view, into
``<task>_<view>_wrist.mp4``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import imageio.v2 as imageio

from deform_guava.demos import demos
from deform_guava.sim.env import make_genesis_env
from deform_guava.demos.scripted import Scripted
from deform_guava.sim.tasks import TASKS
from deform_guava.sim.video import tile

VIEWS = {"closeup": "taskview"}


def render_task(name: str, seed: int, out: Path, size: tuple[int, int], fps: int = 20, wrist: str | None = None,
                backdrop: str = "auto", rig: str | None = None):
    env = make_genesis_env(name, rig=rig, camera_width=size[0], camera_height=size[1], backdrop=backdrop)
    env.reset(seed=seed)
    mounted = env.mounted_cameras() if wrist else []
    suffix = "_wrist" if mounted else ""
    writers = {k: imageio.get_writer(str(out / f"{name}_{k}{suffix}.mp4"), fps=fps, codec="libx264",
                                     pixelformat="yuv420p", macro_block_size=2, quality=8) for k in VIEWS}

    render_s = [0.0]

    def grab():
        t = time.time()
        tiles = [env.capture(cam) for cam in mounted]
        for k, cam in VIEWS.items():
            writers[k].append_data(tile(env.capture(cam), tiles, wrist))
        render_s[0] += time.time() - t

    t0 = time.time()
    grab()
    demos.DEMOS[name](Scripted(env, on_step=grab))
    for _ in range(fps):
        env.step(env.build_action(env._current_joints))
        grab()
    for w in writers.values():
        w.close()
    score = env.rob.score()
    info = {
        "task": name,
        "rig": env.task.rig,
        "instruction": env.task.instruction,
        "seed": seed,
        "control_steps": env._sim_steps,
        "sim_seconds": env.scene.sim_time,
        "wall_seconds": time.time() - t0,
        "score": score,
        "reward": env.rob.reward(),
    }
    info["render_seconds"] = render_s[0]
    info["tiled_cameras"] = mounted
    info["realtime_factor"] = info["sim_seconds"] / info["wall_seconds"]
    info["sim_only_realtime_factor"] = info["sim_seconds"] / (info["wall_seconds"] - render_s[0])
    (out / f"{name}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: info[k] for k in ("task", "control_steps", "wall_seconds", "render_seconds", "realtime_factor",
                                           "sim_only_realtime_factor", "reward")}),
          score["checks"], flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/demos")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--rig", help="run on this rig instead of each task's own")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--wrist", choices=["right", "bottom"],
                    help="tile the robot's link-mounted cameras beside or under each view")
    ap.add_argument("--backdrop", default="auto",
                    help="auto (the seed's HDRI),"
                         " the start of an HDRI file name (MR_INT-004), a .hdr path, or none")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if len(args.tasks) > 1:
        for name in args.tasks:
            subprocess.run([sys.executable, __file__, "--out", args.out, "--tasks", name, "--width", str(args.width),
                            "--height", str(args.height), "--backdrop", args.backdrop, "--seed", str(args.seed)]
                           + (["--wrist", args.wrist] if args.wrist else []) + (["--rig", args.rig] if args.rig else []),
                           check=False)
        return
    for name in args.tasks:
        render_task(name, args.seed, out, (args.width, args.height), wrist=args.wrist, backdrop=args.backdrop,
                    rig=args.rig)


if __name__ == "__main__":
    main()
