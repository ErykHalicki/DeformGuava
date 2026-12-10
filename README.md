# DeformGuava

Deformable and rigid manipulation tasks on Genesis, run through the [guava](https://github.com/hdacnw/guava-release)
tool-calling VLM harness ([project page](https://guava-harness.github.io/)). Teacher rollouts are evaluated and exported
for fine-tuning a student. The rope tasks use the rod solver from
[DLO-Lab](https://arxiv.org/abs/2606.04206), and several tasks are adapted from
[DaXBench](https://arxiv.org/abs/2210.13066).

Runs on Linux x86_64 with an NVIDIA GPU (CUDA 12 wheels); macOS and Windows are not supported. bf16 is not needed.
A local guava VLM and SAM3 take about 17 GB of GPU memory together, or less with `offload: auto` swapping them on one
card; with a hosted VLM only SAM3 (about 3.5 GB) runs locally.

## Setup

```
git clone --recurse-submodules https://github.com/ErykHalicki/DeformGuava.git && cd DeformGuava
uv sync
UV_PROJECT_ENVIRONMENT=.venv-vlm  uv sync --no-default-groups --group vlm
UV_PROJECT_ENVIRONMENT=.venv-sam3 uv sync --no-default-groups --group sam3
.venv-vlm/bin/python scripts/download_weights.py   # SAM3 is gated: request access and `hf auth login` first
```

`genesis_fold_tshirt` also needs pyuipc (IPC cloth): run `uv sync --group ipc` instead of `uv sync`, and keep the flag
on later syncs, which otherwise remove it. The PyPI wheel has kernels for Turing to Blackwell consumer GPUs (sm_75,
80, 86, 89, 120); on others, such as V100 or H100, build one with `bash scripts/build_pyuipc.sh` and install it with
`uv pip install .cache/wheels/pyuipc-*.whl`.

## Use

Start with the scripted demos, which need no models: one video and score per task in `outputs/demos`.

```
PYOPENGL_PLATFORM=egl .venv/bin/python scripts/render_demos.py --tasks genesis_cube_stack_reverse
```

Then evaluate a model, summarize the run and export it as a dataset:

```
.venv/bin/python -m deform_guava.eval.launch configs/layouts/example.yaml
.venv/bin/python -m deform_guava.eval.results outputs/guava/<run>
.venv/bin/python -m deform_guava.train.export outputs/guava/<run> --out outputs/datasets/<name>
```
