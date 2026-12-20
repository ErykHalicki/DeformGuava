# Agent notes

## Simulation

- Run Genesis physics on the CPU backend (`GENESIS_BACKEND=cpu`) unless the task involves liquids (particles, e.g. `genesis_pour_mug`), which stay on the GPU. Single-world rope and rigid scenes step faster on one CPU core than on the GPU (separate ropes 155 vs 277 ms per control step, cube stack 11 vs 38 ms); pour mug is about 6x slower on the CPU. IPC cloth (`genesis_fold_tshirt`) runs on CUDA through libuipc whichever backend Genesis uses.
- One CPU core per world: pin each sim process with `taskset -c <core>` and set `OMP_NUM_THREADS=1`. Extra threads per world do not help, and single-core worlds run side by side with about 2% slowdown each, so scale out with more processes, not more threads.
- Don't render unless the output is needed (a video, frames for a person, or guava's episode loop, which captures a camera image every decision). Build metric-only runs with `make_genesis_env(..., render=False)` and run them without a GPU. When rendering is needed it goes through EGL on the GPU (`PYOPENGL_PLATFORM=egl`), so use a GPU only for those runs.

## Diagnostics

- Diagnose from simulator state and metrics (positions, contacts, scores, logs), not by reading screenshots. Look at images only as a last resort, or when it is clearly much faster than any other way to answer the question.

## Design principles

- Keep the repo clean: no tech debt, no compatibility shims, no "later" TODOs. A change ports every caller it affects in the same go, so nothing is left half on the old path.
- General over one-off: robots, rigs, tasks and renderers go through one shared interface. No special-cased hacks for a single task or arm.
- Few dependencies: prefer small, readable numpy code over a new package for a simple job, and keep robot code (kinematics, planning) independent of the simulator so it also runs on a real arm.
- Simple, swift ports: when moving code to a new interface, do the direct translation; don't add features or redesign behaviour on the way.
- Neutral, portable wording: code, docstrings, README and asset notes never mention private context (personal projects, chats, who made a decision) or machine-specific details (home paths, hostnames, GPUs, local folders). Describe things by what they are, their source and their license.
- Loose parity is enough: after a refactor, results should be similar, not identical. Don't spend time chasing exact or sub-millimetre agreement unless a measurement actually depends on it.
