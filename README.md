# DeformGuava

Deformable and rigid single-arm manipulation tasks on Genesis, driven by guava's tool-calling VLM harness. Teacher
rollouts (hosted models such as Gemini) are evaluated here and exported as a ShareGPT dataset for fine-tuning a
student.

| Path | Contents |
| --- | --- |
| `src/deform_guava/sim/` | Genesis scene, Franka, cameras, the robot env (`env.py`), batched multi-env scenes (`batched.py`) and the tasks (`tasks/`: rope, cloth, T-shirt, pouring, rigid). Rigid tasks use robosuite's object assets, sparse-fetched into `.cache/robosuite`, with its placement samplers vendored in `robosuite_assets.py`. |
| `src/deform_guava/demos/` | Scripted expert demos and the oracle that replays them as tool calls. |
| `src/deform_guava/agent/` | The guava harness: tools, IK and arm control, SAM3 perception client, hosted-model clients, and the episode loop (`engine/episode.py`) and gym-style `RolloutEnv`. |
| `src/deform_guava/eval/` | `run` (one task, one process), `batch` (one task on a batched scene or single-core CPU worlds), `launch` (servers and sim workers from a placement layout in `configs/layouts/`), `results` and `page`. |
| `src/deform_guava/serve/` | Local model servers: the guava VLM (`vlm`, `vlm_batch`) and SAM3 (`sam3`, `sam3_v100`, `sam3_swap`), which can time-share one GPU (`gpu_swap`). |
| `src/deform_guava/train/` | `export` (eval episodes to ShareGPT), per-student adapters in `students/` (Qwen3.5 native, ms-swift), and the GRPO sim server and ms-swift plugin. |
| `configs/` | System prompts, placement layouts. |
| `scripts/` | Slurm launchers (`launch.sh`, `run_sft.sh`, `run_grpo.sh`), the pyuipc build, the training requirements, demo rendering. |
| `third_party/genesis-world` | Submodule: Genesis 1.5 fork, branch `rod-solver`, with the DLO-Lab rope solver (`genesis/engine/solvers/rod_solver.py`). |
| `third_party/sam3` | SAM3 ([facebookresearch/sam3](https://github.com/facebookresearch/sam3) @ `967fdd6`), with `third_party/sam3-importlib-resources.patch` already applied. |

Outputs go to `outputs/`, caches to `.cache/`; both are ignored by git.

## Setup

One `pyproject.toml` and `uv.lock`, three environments that never share an install:

```
git clone --recurse-submodules https://github.com/ErykHalicki/DeformGuava.git
cd DeformGuava
uv sync                                                                        # .venv: sim, eval, export
UV_PROJECT_ENVIRONMENT=.venv-vlm uv sync --no-default-groups --group vlm       # local guava VLM server
UV_PROJECT_ENVIRONMENT=.venv-sam3 uv sync --no-default-groups --group sam3     # SAM3 server
sbatch scripts/build_pyuipc.sh && uv pip install .cache/wheels/pyuipc-*.whl     # IPC cloth (T-shirt) only
```

`uv sync` removes packages the lock does not list, so after installing pyuipc use `uv run` or `uv sync --inexact`.
Training (ms-swift, DeepSpeed, vLLM) lives in its own `.venv-train` built from `scripts/requirements-train.txt`.

## Use

```
bash scripts/launch.sh configs/layouts/proto_gemini4neon_8x5.yaml               # evaluate through Slurm
python -m deform_guava.eval.results outputs/guava/proto_gemini4neon_cachefix
python -m deform_guava.train.export outputs/guava/<run> --out outputs/datasets/<name>
python -m deform_guava.train.students.qwen35 outputs/datasets/<name>/data.jsonl
```

Hosted models read their API key from the environment (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`).
