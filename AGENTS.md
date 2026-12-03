# Agent notes

## Simulation

- Run Genesis physics on the CPU backend (`GENESIS_BACKEND=cpu`) unless the task involves liquids (particles, e.g. `genesis_pour_mug`), which stay on the GPU. Single-world rope and rigid scenes step faster on one CPU core than on the GPU (separate ropes 155 vs 277 ms per control step, cube stack 11 vs 38 ms); pour mug is about 6x slower on the CPU. IPC cloth (`genesis_fold_tshirt`) runs on CUDA through libuipc whichever backend Genesis uses.
- One CPU core per world: pin each sim process with `taskset -c <core>` and set `OMP_NUM_THREADS=1`. Extra threads per world do not help, and single-core worlds run side by side with about 2% slowdown each, so scale out with more processes, not more threads.
- Don't render unless the output is needed (a video, frames for a person, or guava's episode loop, which captures a camera image every decision). Build metric-only runs with `make_genesis_env(..., render=False)` and submit them as CPU-only Slurm jobs without `--gres`. When rendering is needed it goes through EGL on the job's GPU (`PYOPENGL_PLATFORM=egl`), so request a GPU only for those runs.

## Diagnostics

- Diagnose from simulator state and metrics (positions, contacts, scores, logs), not by reading screenshots. Look at images only as a last resort, or when it is clearly much faster than any other way to answer the question.
