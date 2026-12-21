"""Run each task's scripted demo on the Genesis scene and record videos + scores.

    PYOPENGL_PLATFORM=egl python scripts/render_demos.py --tasks genesis_separate_ropes
    PYOPENGL_PLATFORM=egl python scripts/render_demos.py --tasks genesis_separate_ropes --wrist right
    PYOPENGL_PLATFORM=egl python scripts/render_demos.py --tasks genesis_wrap_post --rig bimanual_yam --seed 3

``--rig`` runs the tasks on another rig than their own (``rig.RIGS``). ``--wrist right|bottom`` tiles the robot's link-mounted cameras beside or under each view, into
``<task>_<view>_wrist.mp4``. ``--renderer nyx`` path traces the recorded views (``deform_guava.sim.nyx``, in the
``nyx`` environment), into ``<task>_<view>_nyx.mp4`` and ``<task>_nyx.json``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from deform_guava.demos import demos
from deform_guava.sim.env import make_genesis_env
from deform_guava.sim.nyx import TONEMAPS, Nyx
from deform_guava.demos.scripted import Scripted
from deform_guava.sim.tasks import TASKS
from deform_guava.sim.video import tile

VIEWS = {"closeup": "taskview"}


def render_task(name: str, seed: int, out: Path, size: tuple[int, int], fps: int = 20, wrist: str | None = None,
                backdrop: str = "auto", rig: str | None = None, nyx: Nyx | None = None):
    env = make_genesis_env(name, rig=rig, camera_width=size[0], camera_height=size[1], backdrop=backdrop)
    mounted = env.mounted_cameras() if wrist else []
    if nyx is not None:
        env.nyx = replace(nyx, cameras=(*VIEWS.values(), *mounted))
    env.reset(seed=seed)
    suffix = ("_wrist" if mounted else "") + ("" if nyx is None else "_nyx")
    writers = {k: imageio.get_writer(str(out / f"{name}_{k}{suffix}.mp4"), fps=fps, codec="libx264",
                                     pixelformat="yuv420p", macro_block_size=2, quality=8) for k in VIEWS}

    render_s, gpu_mb = [], [0.0]

    def grab():
        t = time.time()
        tiles = [env.capture(cam) for cam in mounted]
        frames = {k: tile(env.capture(cam), tiles, wrist) for k, cam in VIEWS.items()}
        render_s.append(time.time() - t)
        if nyx is not None:
            free, total = torch.cuda.mem_get_info()
            gpu_mb[0] = max(gpu_mb[0], (total - free) / 2**20)
        for k, frame in frames.items():
            writers[k].append_data(frame)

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
    info["render_seconds"] = sum(render_s)
    info["render_seconds_per_frame"] = float(np.median(render_s))
    info["frames"] = len(render_s)
    info["frame_size"] = list(size)
    info["tiled_cameras"] = mounted
    info["renderer"] = "rasterizer" if nyx is None else {"nyx": asdict(env.nyx)}
    if nyx is not None:
        info["gpu"] = torch.cuda.get_device_name()
        info["gpu_memory_mb"] = round(gpu_mb[0])
    info["realtime_factor"] = info["sim_seconds"] / info["wall_seconds"]
    info["sim_only_realtime_factor"] = info["sim_seconds"] / (info["wall_seconds"] - info["render_seconds"])
    (out / f"{name}{'' if nyx is None else '_nyx'}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: info[k] for k in ("task", "control_steps", "wall_seconds", "render_seconds",
                                           "render_seconds_per_frame", "realtime_factor", "sim_only_realtime_factor",
                                           "reward")}),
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
    ap.add_argument("--renderer", choices=["rasterizer", "nyx"], default="rasterizer")
    ap.add_argument("--spp", type=int, default=Nyx.spp, help="Nyx samples per pixel")
    ap.add_argument("--tonemap", choices=sorted(TONEMAPS), default=Nyx.tonemap, help="Nyx tone mapper")
    ap.add_argument("--exposure", type=float, default=Nyx.exposure, help="Nyx exposure compensation in stops")
    ap.add_argument("--no-denoise", action="store_true", help="leave Nyx frames undenoised")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if len(args.tasks) > 1:
        for name in args.tasks:
            subprocess.run([sys.executable, __file__, "--out", args.out, "--tasks", name, "--width", str(args.width),
                            "--height", str(args.height), "--backdrop", args.backdrop, "--seed", str(args.seed),
                            "--renderer", args.renderer, "--spp", str(args.spp), "--tonemap", args.tonemap,
                            "--exposure", str(args.exposure)]
                           + (["--wrist", args.wrist] if args.wrist else []) + (["--rig", args.rig] if args.rig else [])
                           + (["--no-denoise"] if args.no_denoise else []),
                           check=False)
        return
    nyx = Nyx(args.spp, not args.no_denoise, args.tonemap, args.exposure) if args.renderer == "nyx" else None
    for name in args.tasks:
        render_task(name, args.seed, out, (args.width, args.height), wrist=args.wrist, backdrop=args.backdrop,
                    rig=args.rig, nyx=nyx)


if __name__ == "__main__":
    main()
