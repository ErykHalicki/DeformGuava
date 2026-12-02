# DeformGuava

DaXBench-style deformable manipulation tasks for guava agents.

| Path | Contents |
| --- | --- |
| `genesis-world/` | Submodule: Genesis 1.5 fork, branch `rod-solver`, with the DLO-Lab rope solver (`genesis/engine/solvers/rod_solver.py`). |
| `genesis_deformables/` | Single-arm deformable tasks on Genesis (rope, cloth and shirt folding, pouring) with a guava-compatible environment, scripted demos, and the scripts that run guava on them (`scripts/guava_eval.sh`, `scripts/vlm_serve.sh`) and rebuild pyuipc for the V100 (`scripts/build_pyuipc.sh`). |
| `genesis_rod/.venv` | The Python 3.12 environment for the Genesis fork and the tasks. |
| `genesis-world/examples/rod/` | DLO-Lab's `grasp_rod` and `quick_example` ported to Genesis 1.5 (`*_port.py`), the same scripts on DLO-Lab's Genesis 1.0 (`*_ref.py`), a thick-rope friction grasp, a trajectory comparison and state/setter/render checks. |
| `guava-release/` | Submodule: guava, the agent harness. |

## Setup

```
git clone --recurse-submodules https://github.com/ErykHalicki/DeformGuava.git
cd DeformGuava/genesis_rod
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python -e ../genesis-world mediapy
```

The reference scripts (`*_ref.py`) need DLO-Lab's own Genesis 1.0 (github.com/UMass-Embodied-AGI/DLO-Lab) installed in a second environment; their saved outputs are the `log_*_ref.npy` files.

## Use

```
cd genesis-world/examples/rod
../../../genesis_rod/.venv/bin/python quick_example_port.py -n 1
../../../genesis_rod/.venv/bin/python grasp_rod_thick.py -n 1 -o video
../../../genesis_rod/.venv/bin/python check_state.py
python compare.py   # after running both the *_port.py and *_ref.py scripts
```
