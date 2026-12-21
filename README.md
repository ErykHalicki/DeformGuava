# DeformGuava

Deformable and rigid manipulation tasks on Genesis, run through the [guava](https://github.com/hdacnw/guava-release)
tool-calling VLM harness ([project page](https://guava-harness.github.io/)). Teacher rollouts are evaluated and exported
for fine-tuning a student. Most tasks come from [DLO-Lab](https://arxiv.org/abs/2606.04206), and the rope
tasks use its rod solver.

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
.venv/bin/python scripts/fetch_assets.py           # HDRI backdrops, private: optional, see below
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

Each task runs on a rig (`src/deform_guava/sim/rig.py`), which fixes the arms, the table and the cameras that frame
them; a task names it in `Task.rig` and places its objects through `scene.rig` (`table_point`, `table_bounds`,
`reachable`). `franka` is a single Panda in guava's robosuite layout. `bimanual_yam` is two I2RT YAM arms with
linear_4310 grippers in RoboDojo's dual-arm layout: a 1.1 m x 1.4 m table with its top at 0.765 m, the bases 0.6 m
apart and 0.15 m in from the near edge on 11 mm riser plates, a head camera and a wrist camera per arm.
`bimanual_rig(...)` builds such a station from the arm model, base spacing, table size and height, risers and cameras.
`genesis_fold_tshirt` runs on `bimanual_yam`, whose model is vendored from mujoco_menagerie in
`src/deform_guava/sim/assets/yam`. `make_genesis_env(task, rig=...)` builds a task on another rig: every task builds
and steps on both, and the scripted demos and the guava harness drive the rig's first arm.

Each robot is one `ArmModel` (`FRANKA_ARM` in `sim/franka.py`, `YAM_ARM` in `sim/yam.py`): its URDF and links, TCP and
end-effector frames, home pose, gains, gripper and wrist cameras, and how to load it into Genesis. Its kinematics come
straight from the URDF through `sim/kinematics.py` (`Chain`: forward kinematics, Jacobian and bounded least-squares
IK within the URDF's joint limits), which is numpy and scipy only, so the same code plans for a real arm. The Franka
reads Genesis's `panda_bullet/panda.urdf` and the YAM `assets/yam/yam.urdf`, its arm chain converted from the MJCF.
`scene.arms[i]` is the simulated arm (`ik`, `tcp_world`, `down_rotation`, `finger_opening`, ...), in world
coordinates.

`--wrist right` (or `bottom`) tiles the rig's wrist camera views beside (or under) the main one, into
`<task>_closeup_wrist.mp4`.

Rendered scenes stand in an HDRI room on a wooden table. The six interior panoramas in
`deform_guava.sim.backdrop.HDRIS` are dealt per seed (`photo_studio_loft_hall` for seed 0) and read from
`.cache/assets/hdri`. They live in a private Hugging Face dataset of the DeformGuava organization; with access, `.venv/bin/python
scripts/fetch_assets.py` downloads them at a pinned revision. Without them, scenes render in the plain room with a
warning. The table wears the plank texture of Poly Haven's `wooden_table_02` (CC0), vendored under
`src/deform_guava/sim/assets/textures` (sources and licenses of all vendored files are in
`src/deform_guava/sim/assets/README.md`). `--backdrop <name>` on
the demo and evaluation scripts, `make_genesis_env(task, backdrop=<name>)` or `eval: {backdrop: <name>}` in a layout
pins one (the start of a file name there, e.g. `MR_INT-004`, or a path to an equirectangular `.hdr` file), and
`none` keeps the plain room. Environments batched in one scene share the backdrop of their first seed.

### Path-traced renders (Nyx)

Genesis's [Nyx](https://github.com/Genesis-Embodied-AI/gs-nyx-plugin) plugin path traces the recorded views instead
of rasterizing them. It needs an older numpy than the simulator, so it lives in its own environment, from the `nyx`
dependency group (the plugin is pinned to a fork ported to Genesis 1.5):

```
UV_PROJECT_ENVIRONMENT=.venv-nyx uv sync --no-default-groups --group nyx --group ipc
PYOPENGL_PLATFORM=egl .venv-nyx/bin/python scripts/render_demos.py --tasks genesis_cube_stack_reverse --renderer nyx
```

This writes `<task>_closeup_nyx.mp4` and `<task>_nyx.json`, which records the render settings, the median render time
per frame and the peak GPU memory. `--spp` (32), `--tonemap` (`neutral`, `aces` or `reinhard`), `--exposure` (stops)
and `--no-denoise` set the tracer. The scene is lit by its backdrop HDRI alone, so Nyx needs the panoramas above. It
exports the robots, the table with its planks, rigid objects, rope tubes, the IPC cloth and the reconstructed liquid
surface, which renders opaque. In code, `make_genesis_env(task, nyx=Nyx(...))` (`deform_guava.sim.nyx`) traces the
cameras in `Nyx.cameras` (all by default); depth still comes from the rasterizer. Nyx writes its scene export under
`__nyx_cache__/` in the working directory.

Then evaluate a model, summarize the run and export it as a dataset:

```
.venv/bin/python -m deform_guava.eval.launch configs/layouts/example.yaml
.venv/bin/python -m deform_guava.eval.results outputs/guava/<run>
.venv/bin/python -m deform_guava.train.export outputs/guava/<run> --out outputs/datasets/<name>
```

Two harnesses drive the model, picked by `eval: {harness: guava | code}` in a layout or `--harness` on
`deform_guava.eval.run` and `deform_guava.eval.batch`; both share the env setup, scoring, run folders and export.
`guava` (the default) is the tool-calling harness above, on the rig's first arm. `code` (`deform_guava.agent.code`)
has the model reply with an intent and a block of Python, run in a persistent namespace in a child process. The
namespace holds one object per arm of the task's own rig (`arm` on the Franka, `left` and `right` on the YAM pair)
with joint, end-effector and gripper motion planned through the URDF kinematics, renderer depth and point clouds,
camera projection, SAM3 `locate`/`segment` and drawing, plus `show` and `done`. The model sees the layout camera and
the rig's wrist cameras (`eval: {cameras: [...]}` overrides them). Motion blocks only in simulated time, so in a
batched scene an episode waiting on its code or its model holds its arm while the others keep stepping; tasks that
cannot batch run one process per trial as with guava. `--sam3-url none` runs it without SAM3.
