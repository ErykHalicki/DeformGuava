"""Scripted expert demonstrations (DaXBench-style macro actions) for each task."""
from __future__ import annotations

import numpy as np

from deform_guava.sim import franka as F
from deform_guava.demos.scripted import _axis_angle
from deform_guava.sim.tasks import pour, pour_mug


POUR_AIM = np.array([-0.045, 0.03])


def pour_demo(s, shift=0.02, tilt_steps=80, tilt=-110):
    task = s.env.task
    bowl = np.array([task.bowl_xy[0], task.bowl_xy[1]]) + POUR_AIM
    cup_off = pour.CUP_R - 0.5 * pour.CUP_WALL
    above = np.array([bowl[0], bowl[1] - cup_off + shift,
                      F.TABLE_TOP_Z + pour.BOWL_H + 0.08 + pour.CUP_H - pour.GRIP_DEPTH])
    s.wait(4)
    s.move(above, steps=24)
    s.rotate(tilt, "y", steps=tilt_steps, hold=40)
    s.move(s.pos + np.array([0.0, -0.06, 0.12]), steps=14)
    s.rotate(-tilt, "y", steps=40, hold=6)


def pour_mug_demo(s, tilt=-125.0, lip_dz=0.035, lift=0.10, aim=(0.0, 0.0)):
    """Top-down pinch on the mug handle's top bar, lift, carry the lip over the bowl, tilt about the jaw axis,
    raise, tilt back, put the mug down where it was and let go."""
    task, scene = s.env.task, s.env.scene
    M = pour_mug
    R = F.down_rotation(0.0)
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
    target = np.array([task.bowl_xy[0] + aim[0], task.bowl_xy[1] + aim[1], F.TABLE_TOP_Z + M.BOWL_H + lip_dz])
    s.move(target - lip_rel, steps=40, hold=4)
    s.rotate(tilt, "x", steps=50, hold=30)
    s.move(s.pos + [0, 0, 0.08], steps=12)
    s.rotate(-tilt, "x", steps=40, hold=4)
    s.move(g + [0, 0, lift], steps=40)
    s.move(g + [0, 0, 0.004], steps=24, hold=4)
    s.gripper(1.0, 12)
    s.move(s.pos + [0, 0, 0.10], steps=16)
    s.wait(10)


PUSH_Z = F.TABLE_TOP_Z + 0.0125
HOVER_Z = F.TABLE_TOP_Z + 0.10


def push_rope_demo(s, max_pushes=12):
    env = s.env
    task = env.task
    R = F.down_rotation(np.pi / 2)
    s.gripper(0.0, 2)
    for k in range(max_pushes):
        c = task.centerline_of(env.scene)
        goal = task.goal
        if np.mean(np.linalg.norm(c - goal, axis=1)) > np.mean(np.linalg.norm(c[::-1] - goal, axis=1)):
            goal = goal[::-1]
        dev = goal[:, :2] - c[:, :2]
        err = np.linalg.norm(dev, axis=1)
        err[:3] = err[-3:] = 0.0
        i = int(np.argmax(err))
        if err[i] < 0.012 or env.rob.score()["success"]:
            break
        d = dev[i] / err[i]
        pt = c[i, :2]
        back = 0.05
        while back < 0.2:
            start = pt - d * back
            if np.min(np.linalg.norm(c[:, :2] - start, axis=1)) > 0.035 and abs(start[0]) < 0.3 and abs(start[1]) < 0.3:
                break
            back += 0.01
        end = pt + dev[i] + d * 0.015
        s.move([start[0], start[1], HOVER_Z], R, steps=14)
        s.move([start[0], start[1], PUSH_Z], R, steps=8)
        s.move([end[0], end[1], PUSH_Z], R, steps=int(np.clip(np.linalg.norm(end - start) / 0.012, 8, 30)), hold=2)
        s.move([end[0], end[1], HOVER_Z], R, steps=8)
    s.wait(10)


def whip_rope_demo(s):
    env = s.env
    task = env.task
    f = task.flick
    hold = task.hold + np.array([0.0, 0.0, 0.004])
    d3 = np.array([np.cos(f["angle"]), np.sin(f["angle"]), 0.0])
    R = F.down_rotation(np.pi / 2)
    up = np.array([0.0, 0.0, f["lift"]])
    s.wait(3)
    s.move(hold + up - f["back"] * d3, R, steps=12)
    s.move(hold + 0.5 * up + 0.5 * f["reach"] * d3, R, steps=f["snap"])
    s.move(hold + f["reach"] * d3 + np.array([0.0, 0.0, 0.03]), R, steps=f["snap"])
    s.wait(30)


def fold_demo(s):
    env = s.env
    task = env.task
    R = F.down_rotation(np.pi / 2)
    s.gripper(1.0, 2)
    layers = 1
    for f in task.folds:
        pick, place = f.pick, f.place
        grasp_z = F.TABLE_TOP_Z + 0.008
        s.move([pick[0], pick[1], F.TABLE_TOP_Z + 0.10], R, steps=16)
        s.move([pick[0], pick[1], grasp_z], R, steps=10)
        s.gripper(0.0, 14)
        s.move([pick[0], pick[1], F.TABLE_TOP_Z + 0.09], R, steps=14)
        mid = 0.5 * (pick + place)
        s.move([mid[0], mid[1], F.TABLE_TOP_Z + 0.11], R, steps=14)
        s.move([place[0], place[1], F.TABLE_TOP_Z + 0.05 + 0.006 * layers], R, steps=14)
        s.move([place[0], place[1], F.TABLE_TOP_Z + 0.012 + 0.006 * layers], R, steps=6)
        s.gripper(1.0, 10)
        s.move([place[0], place[1], F.TABLE_TOP_Z + 0.10], R, steps=10)
        layers += 1
        s.wait(8)


TSHIRT = dict(settle=10, grasp_dz=0.007, close_steps=14, arc_height=0.8, min_height=0.04, arc_points=14, arc_steps=3,
              place_dz=0.02, overshoot=0.025, open_steps=10, sweep=dict(sleeve=0.04, hem=0.0), sweep_dz=0.01,
              sweep_steps=8, retreat_steps=12, probe=0.02)


def _cloth_top(s, xy, r):
    p = s.env.scene.positions("cloth")
    near = np.linalg.norm(p[:, :2] - xy, axis=1) < r
    return max(F.TABLE_TOP_Z, float(p[near, 2].max())) if near.any() else F.TABLE_TOP_Z


def tshirt_fold_demo(s):
    """Each fold grasps the tracked pick point just below the local cloth top (as a depth-based grasp would), swings it
    about the crease on a slack half circle a little past its mirror image, lets go a little above the cloth and
    sweeps the open fingers on across a sleeve fold so the released flap lies down."""
    task = s.env.task
    p = TSHIRT
    s.gripper(1.0, 2)
    s.wait(p["settle"])
    for f in task.folds:
        pick, place = s.env.scene.positions("cloth")[f.pick_vertex, :2], f.place
        u = (place - pick) / np.linalg.norm(place - pick)
        R = F.down_rotation(task.yaw + f.grip_yaw)
        z0 = _cloth_top(s, pick, p["probe"]) + p["grasp_dz"]
        s.move([pick[0], pick[1], z0 + 0.07], R, steps=16)
        s.move([pick[0], pick[1], z0], R, steps=10)
        s.gripper(0.0, p["close_steps"])
        end = place + p["overshoot"] * u
        z1 = _cloth_top(s, end, p["probe"]) + p["place_dz"]
        c, r = 0.5 * (pick + place), 0.5 * np.linalg.norm(place - pick)
        h = max(p["arc_height"] * r, p["min_height"])
        for th in np.linspace(0.0, np.pi, p["arc_points"] + 1)[1:]:
            xy = c + np.cos(th) * (pick - c) + p["overshoot"] * th / np.pi * u
            z = z0 + (z1 - z0) * th / np.pi + h * np.sin(th)
            s.move([xy[0], xy[1], z], R, steps=p["arc_steps"])
        s.gripper(1.0, p["open_steps"])
        out = end + p["sweep"][f.kind] * u
        if p["sweep"][f.kind] > 0:
            s.move([out[0], out[1], z1 + p["sweep_dz"]], R, steps=p["sweep_steps"])
        s.move([out[0], out[1], z1 + 0.07], R, steps=p["retreat_steps"])
        s.wait(4)
    s.move([0.1, 0.0, 1.0], F.down_rotation(task.yaw), steps=20)


DEMOS = {
    "genesis_pour_water": pour_demo,
    "genesis_pour_soup": pour_demo,
    "genesis_push_rope": push_rope_demo,
    "genesis_whip_rope": whip_rope_demo,
    "genesis_fold_cloth_1": fold_demo,
    "genesis_fold_cloth_3": fold_demo,
    "genesis_fold_tshirt": tshirt_fold_demo,
    "genesis_pour_mug": pour_mug_demo,
}

from deform_guava.demos.rope_demos import DEMOS as _ROPE_DEMOS  # noqa: E402

DEMOS.update(_ROPE_DEMOS)

from deform_guava.demos.rigid_demos import DEMOS as _RIGID_DEMOS  # noqa: E402

DEMOS.update(_RIGID_DEMOS)
