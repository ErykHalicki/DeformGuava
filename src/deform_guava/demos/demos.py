"""Scripted expert demonstrations (macro actions) for each task."""
from __future__ import annotations

import numpy as np

from deform_guava.demos.scripted import _axis_angle
from deform_guava.sim.tasks import pour_mug


def pour_mug_demo(s, tilt=-125.0, lip_dz=0.035, lift=0.10, aim=(0.0, 0.0)):
    """Top-down pinch on the mug handle's top bar, lift, carry the lip over the bowl, tilt about the jaw axis,
    raise, tilt back, put the mug down where it was and let go."""
    task, scene = s.env.task, s.env.scene
    M = pour_mug
    R = s.arms[0].down_rotation(0.0)
    s.gripper(1.0, 2)
    s.wait(10)
    g = task.grasp_point(scene)
    s.move(g + [0, 0, 0.10], R, steps=30)
    s.move(g + [0, 0, -0.001], R, steps=16, hold=2)
    s.gripper(0.0, 14)
    s.move(s.pos + [0, 0, lift], steps=24)
    T = task.mug_pose(scene)
    lip = np.array([-M.CUP_R + 0.5 * M.CUP_WALL, 0.0, M.CUP_H]) - np.array([M.GRASP_U, 0.0, M.HANDLE_TOP_Z])
    lip_rel = _axis_angle(np.array([1.0, 0.0, 0.0]), np.deg2rad(tilt)) @ T[:3, :3] @ lip
    target = np.array([task.bowl_xy[0] + aim[0], task.bowl_xy[1] + aim[1], task.top + M.BOWL_H + lip_dz])
    s.move(target - lip_rel, steps=40, hold=4)
    s.rotate(tilt, "x", steps=50, hold=30)
    s.move(s.pos + [0, 0, 0.08], steps=12)
    s.rotate(-tilt, "x", steps=40, hold=4)
    s.move(g + [0, 0, lift], steps=40)
    s.move(g + [0, 0, 0.004], steps=24, hold=4)
    s.gripper(1.0, 12)
    s.move(s.pos + [0, 0, 0.10], steps=16)
    s.wait(10)


TSHIRT = dict(settle=10, open=0.6, grasp_dz=0.011, close_steps=14, arc_height=0.8, min_height=0.04, arc_points=14,
              arc_steps=3, place_dz=0.02, overshoot=0.025, open_steps=10, sweep=dict(sleeve=0.04, hem=0.0),
              sweep_dz=0.01, sweep_steps=8, retreat_steps=12, probe=0.02, transit_speed=np.inf, transit_turn=np.inf)


def _cloth_top(s, xy, r):
    p = s.env.scene.positions("cloth")
    top = s.env.scene.rig.table_top_z
    near = np.linalg.norm(p[:, :2] - xy, axis=1) < r
    return max(top, float(p[near, 2].max())) if near.any() else top


def fold_arc(pick, place, z0, z1, p=TSHIRT):
    """Waypoints of a slack half circle about the crease, from the pick to a little past its mirror image."""
    u = (place - pick) / np.linalg.norm(place - pick)
    c, r = 0.5 * (pick + place), 0.5 * np.linalg.norm(place - pick)
    h = max(p["arc_height"] * r, p["min_height"])
    th = np.linspace(0.0, np.pi, p["arc_points"] + 1)[1:, None]
    xy = c + np.cos(th) * (pick - c) + p["overshoot"] * th / np.pi * u
    return np.concatenate([xy, z0 + (z1 - z0) * th / np.pi + h * np.sin(th)], 1)


def _transit_steps(s, targets, p=TSHIRT):
    """Control steps for the arms to reach their (position, rotation) targets within the transit speed limits."""
    need = 0.0
    for i, (pos, R) in targets.items():
        turn = np.arccos(np.clip(0.5 * (np.trace(s.Rs[i].T @ R) - 1.0), -1.0, 1.0))
        need = max(need, np.linalg.norm(np.asarray(pos) - s.poss[i]) / p["transit_speed"], turn / p["transit_turn"])
    return max(16, int(np.ceil(need / s.env.scene.CONTROL_DT)))


def tshirt_fold_demo(s):
    """Fold as a person does: both sleeves in, then the bottom half up by its two hem corners. Each fold goes to
    the arm nearest its pick, and the arms that have one move together, so two arms do each pair at once and a
    single arm does them in turn. A hand grasps its tracked pick point just above the local cloth top (as a
    depth-based grasp would), swings it about the crease on a slack half circle a little past its mirror image and
    lets go a little above the cloth; after a sleeve fold the open fingers sweep on so the released flap lies down."""
    task, scene = s.env.task, s.env.scene
    p = TSHIRT
    home = {i: (s.poss[i].copy(), s.Rs[i].copy()) for i in range(len(scene.arms))}
    s.grippers({i: p["open"] for i in home}, 2)
    s.wait(p["settle"])
    for kind in ("sleeve", "hem"):
        todo = [f for f in task.folds if f.kind == kind]
        while todo:
            folds = {}
            for f in list(todo):
                i = scene.rig.nearest_arm(f.pick)
                if i not in folds:
                    folds[i] = f
                    todo.remove(f)
            _fold_together(s, folds, kind, p)
    s.move_arms(home, steps=_transit_steps(s, home, p))


def _fold_together(s, folds, kind, p):
    task, scene = s.env.task, s.env.scene
    cloth = scene.positions("cloth")
    pick = {i: cloth[f.pick_vertex, :2].copy() for i, f in folds.items()}
    R = {i: scene.arms[i].down_rotation(task.yaw + f.grip_yaw, pick[i]) for i, f in folds.items()}
    z0 = {i: _cloth_top(s, pick[i], p["probe"]) + p["grasp_dz"] for i in folds}
    hover = {i: (np.array([*pick[i], z0[i] + 0.07]), R[i]) for i in folds}
    s.move_arms(hover, steps=_transit_steps(s, hover, p))
    s.move_arms({i: [*pick[i], z0[i]] for i in folds}, steps=10)
    s.grippers({i: 0.0 for i in folds}, p["close_steps"])
    u = {i: (f.place - pick[i]) / np.linalg.norm(f.place - pick[i]) for i, f in folds.items()}
    end = {i: f.place + p["overshoot"] * u[i] for i, f in folds.items()}
    z1 = {i: _cloth_top(s, end[i], p["probe"]) + p["place_dz"] for i in folds}
    arc = {i: fold_arc(pick[i], f.place, z0[i], z1[i], p) for i, f in folds.items()}
    for k in range(p["arc_points"]):
        s.move_arms({i: arc[i][k] for i in folds}, steps=p["arc_steps"])
    s.grippers({i: p["open"] for i in folds}, p["open_steps"])
    out = {i: end[i] + p["sweep"][kind] * u[i] for i in folds}
    if p["sweep"][kind] > 0:
        s.move_arms({i: [*out[i], z1[i] + p["sweep_dz"]] for i in folds}, steps=p["sweep_steps"])
    s.move_arms({i: [*out[i], z1[i] + 0.07] for i in folds}, steps=p["retreat_steps"])
    s.wait(4)


DEMOS = {
    "genesis_fold_tshirt": tshirt_fold_demo,
    "genesis_pour_mug": pour_mug_demo,
}

from deform_guava.demos.rope_demos import DEMOS as _ROPE_DEMOS  # noqa: E402

DEMOS.update(_ROPE_DEMOS)

from deform_guava.demos.rigid_demos import DEMOS as _RIGID_DEMOS  # noqa: E402

DEMOS.update(_RIGID_DEMOS)
