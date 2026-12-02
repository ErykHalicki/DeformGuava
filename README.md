# DeformGuava

DaXBench-style deformable manipulation tasks for guava agents.

| Path | Contents |
| --- | --- |
| `genesis-world/` | Submodule: Genesis 1.5 fork, branch `rod-solver`, with the DLO-Lab rope solver (`genesis/engine/solvers/rod_solver.py`). |
| `genesis_rod/examples/` | DLO-Lab's `grasp_rod` and `quick_example` ported to Genesis 1.5 (`*_port.py`), the same scripts on DLO-Lab's Genesis 1.0 (`*_ref.py`), a thick-rope friction grasp, a trajectory comparison and state/setter/render checks. |
| `DLO-Lab/` | Submodule: DLO-Lab, the reference for the rope physics. |
| `guava-release/` | Submodule: guava, the agent harness. |
| `newton_deformables/` | Earlier DaXBench tasks on Newton's implicit MPM solver. |
| `related_work/`, `sim_preview/` | Related-work notes and simulator preview videos. |

## Setup

```
git clone --recurse-submodules https://github.com/ErykHalicki/DeformGuava.git
cd DeformGuava/genesis_rod
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python -e ../genesis-world mediapy
```

The reference scripts (`*_ref.py`) run in a second environment with `uv pip install -e ../DLO-Lab` instead of `../genesis-world`.

## Use

```
cd genesis_rod/examples
../.venv/bin/python quick_example_port.py -n 1
../.venv/bin/python grasp_rod_thick.py -n 1 -o video
../.venv/bin/python check_state.py
python compare.py   # after running both the *_port.py and *_ref.py scripts
```
