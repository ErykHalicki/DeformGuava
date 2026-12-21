"""Run a task's scripted demo on B envs of one batched Genesis scene and report per-env scores and throughput.

    PYOPENGL_PLATFORM=egl python scripts/batch_demos.py --task genesis_separate_ropes --batch 4 --out outputs/demos/batch

``--renderer nyx`` path traces the videos (``deform_guava.sim.nyx``, in the ``nyx`` environment).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from deform_guava.demos import demos
from deform_guava.demos.scripted import Scripted
from deform_guava.sim.batched import BatchCore, GpuMemSampler, cpu_backend
from deform_guava.sim.nyx import TONEMAPS, Nyx


def demo_job(name, seed, out, camera, fps, video):
    def job(env):
        env.reset(seed=seed)
        writer = imageio.get_writer(str(out / f"{name}_env{env.i}_seed{seed}.mp4"), fps=fps, codec="libx264",
                                    pixelformat="yuv420p", macro_block_size=2, quality=8) if video else None
        render_s = [0.0]

        def grab():
            if writer is not None:
                t = time.time()
                writer.append_data(env.capture(camera))
                render_s[0] += time.time() - t

        grab()
        t0 = time.time()
        demos.DEMOS[name](Scripted(env, on_step=grab))
        for _ in range(fps):
            env.step(env.build_action(env._current_joints))
            grab()
        if writer is not None:
            writer.close()
        score = env.rob.score()
        return {"env": env.i, "seed": seed, "control_steps": env._sim_steps, "sim_seconds": env.scene.sim_time,
                "episode_wall_seconds": time.time() - t0, "render_seconds": render_s[0], "success": score["success"],
                "checks": score["checks"], "metrics": score["metrics"], "reward": env.rob.reward()}
    return job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--rig", help="run on another rig than the task's own (rig.RIGS)")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--camera", default="taskview")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--backdrop", default="auto",
                    help="auto (the first seed's HDRI),"
                         " the start of an HDRI file name (MR_INT-004), a .hdr path, or none")
    ap.add_argument("--out", default="outputs/demos/batch")
    ap.add_argument("--cpu", action="store_true", help="Genesis CPU backend (for logic tests)")
    ap.add_argument("--renderer", choices=["rasterizer", "nyx"], default="rasterizer")
    ap.add_argument("--spp", type=int, default=Nyx.spp, help="Nyx samples per pixel")
    ap.add_argument("--tonemap", choices=sorted(TONEMAPS), default=Nyx.tonemap, help="Nyx tone mapper")
    a = ap.parse_args()
    if a.cpu:
        cpu_backend(a.task)
    seeds = a.seeds if a.seeds else list(range(a.batch))
    out = Path(a.out) / a.task
    out.mkdir(parents=True, exist_ok=True)
    mem = GpuMemSampler()
    t = time.time()
    core = BatchCore(a.task, seeds[:a.batch], cameras=[a.camera], cam_size=(a.width, a.height),
                     render=not a.no_video, layout_seeds=seeds, backdrop=a.backdrop, rig=a.rig,
                     nyx=Nyx(spp=a.spp, tonemap=a.tonemap) if a.renderer == "nyx" else None)
    build_s = time.time() - t
    t = time.time()
    results = core.run([demo_job(a.task, s, out, a.camera, a.fps, not a.no_video) for s in seeds])
    wall = time.time() - t
    for r in results:
        if isinstance(r, BaseException):
            raise r
    sim = sum(r["sim_seconds"] for r in results)
    info = {"task": a.task, "batch": a.batch, "seeds": seeds, "camera_size": [a.width, a.height],
            "video": not a.no_video, "build_seconds": build_s, "wall_seconds": wall, "scene_steps": core.steps,
            "step_seconds": core.step_seconds, "env_sim_seconds": sim, "aggregate_realtime_factor": sim / wall,
            "step_only_realtime_factor": core.steps * core.scene.CONTROL_DT * a.batch / core.step_seconds,
            "gpu_peak_mib": mem.stop(), "success_rate": float(np.mean([r["success"] for r in results])), "envs": results}
    (out / "batch_demos.json").write_text(json.dumps(info, indent=2, default=float))
    for r in results:
        print(json.dumps({k: r[k] for k in ("env", "seed", "success", "control_steps", "reward")}), r["metrics"])
    print(json.dumps({k: v for k, v in info.items() if k != "envs"}, default=float), flush=True)


if __name__ == "__main__":
    main()
