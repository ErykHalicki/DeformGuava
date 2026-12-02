# newton_deformables

DaXBench-style deformable manipulation scenes on Newton's implicit MPM solver (`SolverImplicitMPM`),
driven by a kinematic Franka FR3 and exposed through guava's `RoboEnv` interface.

| DaXBench task | Newton task | Material |
| --- | --- | --- |
| Pour-Water | `newton_pour_water` | MPM liquid |
| Pour-Soup | `newton_pour_soup` | MPM liquid + elastic tofu / carrot pieces |
| Push-Rope | `newton_push_rope` | elastic MPM rope, closed-gripper pushes |
| Whip-Rope | `newton_whip_rope` | elastic MPM rope held at one end; goal from a hidden whip rollout |
| Fold-Cloth-1 / -3 | `newton_fold_cloth_1`, `newton_fold_cloth_3` | thin elastoplastic MPM plate |
| Fold-T-shirt | `newton_fold_tshirt` | T-shirt-shaped MPM plate |

## Setup

```
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[guava]" gitpython
uv pip install --python .venv/bin/python --no-deps -e ../guava-release   # optional: guava harness
```

On eryk-pc run simulation on CPU for small checks and on the RTX 2060 for rollouts
(`CUDA_VISIBLE_DEVICES=1`, device `cuda:0`); the V100 needs a CUDA 12 build of Warp.

## Use

```python
from newton_deformables.env import make_newton_env
env = make_newton_env("newton_fold_cloth_1", device="cuda:0")
env.reset(seed=0)
env.step(env.build_action(env._current_joints))       # 8-D [7 joint targets, gripper] like guava
rgb, depth, K, pose_cv_base = env.capture_with_depth()  # what SAM3 perception consumes
env.rob.score()                                        # guava task-owned result dict
```

With guava installed, `newton_deformables.guava_adapter.install()` makes `guava.sim.tasks.make_env(cfg)`
return these envs for `cfg.task = "newton_*"` and routes guava's camera helpers, so `RobotArm`,
`IKPoseSolver`, the tool layer and SAM3 perception run unchanged.

## Layout

- `scene.py`: Newton model, kinematic arm, MPM solver, rigid and particle grasp attachments
- `franka.py`: FR3 kinematics and IK, matching guava's eef frame (pybullet `panda_grasptarget`)
- `camera.py`: raytraced RGB-D cameras with guava's robosuite camera names and intrinsics
- `tasks/`: task definitions (scene construction, goal, score, reward)
- `demos.py`, `scripted.py`: scripted expert demos
- `scripts/render_demos.py`, `scripts/make_page.py`: videos and the HTML summary page

## Notes

- Control is 20 Hz, matching guava. The arm tracks joint targets under a speed limit and moves MPM colliders.
- Close the gripper on cloth or rope and the particles between the pads are pinned to the TCP until it opens
  (the finger stalls, so `RobotArm.grasp()` returns `grasped`). Pour tasks start with the cup welded to the gripper.
- The pour tasks use 8 substeps: with fewer, falling liquid tunnels through thin colliders.
- GPU MPM is not bit-reproducible, so the whip goal replay agrees with the goal to a few centimetres.
