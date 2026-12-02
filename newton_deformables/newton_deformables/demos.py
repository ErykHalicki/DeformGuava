"""Scripted expert demonstrations (DaXBench-style macro actions) for each task."""
from __future__ import annotations

import numpy as np

from . import franka as F
from .tasks import pour


def pour_demo(s, shift=0.02, tilt_steps=80, tilt=-110):
    task = s.env.task
    bowl = np.array([task.bowl_xy[0], task.bowl_xy[1]])
    cup_off = pour.CUP_R - 0.5 * pour.CUP_WALL
    above = np.array([bowl[0], bowl[1] - cup_off + shift,
                      F.TABLE_TOP_Z + pour.BOWL_H + 0.12 + pour.CUP_H - pour.GRIP_DEPTH])
    s.wait(4)
    s.move(above, steps=24)
    s.rotate(tilt, "y", steps=tilt_steps, hold=40)
    s.move(s.pos + np.array([0.0, -0.06, 0.12]), steps=14)
    s.rotate(-tilt, "y", steps=40, hold=6)


PUSH_Z = F.TABLE_TOP_Z + 0.0125
HOVER_Z = F.TABLE_TOP_Z + 0.10


def push_rope_demo(s, max_pushes=12):
    env = s.env
    task = env.task
    R = F.down_rotation(np.pi / 2)
    s.gripper(0.0, 2)
    for k in range(max_pushes):
        p = env.scene.group_positions("rope")
        c = task.centerline(p, task.s)
        goal = task.goal
        if np.nanmean(np.linalg.norm(c - goal, axis=1)) > np.nanmean(np.linalg.norm(c[::-1] - goal, axis=1)):
            goal = goal[::-1]
        dev = goal[:, :2] - c[:, :2]
        err = np.linalg.norm(dev, axis=1)
        err[:3] = err[-3:] = 0.0
        i = int(np.nanargmax(err))
        if err[i] < 0.012 or env.rob.score()["success"]:
            break
        d = dev[i] / err[i]
        pt = c[i, :2]
        back = 0.05
        while back < 0.2:
            start = pt - d * back
            if np.nanmin(np.linalg.norm(c[:, :2] - start, axis=1)) > 0.035 and abs(start[0]) < 0.3 and abs(start[1]) < 0.3:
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
        grasp_z = F.TABLE_TOP_Z + 0.0125
        s.move([pick[0], pick[1], F.TABLE_TOP_Z + 0.10], R, steps=16)
        s.move([pick[0], pick[1], grasp_z], R, steps=10)
        s.gripper(0.0, 14)
        s.move([pick[0], pick[1], F.TABLE_TOP_Z + 0.09], R, steps=14)
        mid = 0.5 * (pick + place)
        s.move([mid[0], mid[1], F.TABLE_TOP_Z + 0.11], R, steps=14)
        s.move([place[0], place[1], F.TABLE_TOP_Z + 0.05 + 0.012 * layers], R, steps=14)
        s.move([place[0], place[1], F.TABLE_TOP_Z + 0.014 + 0.012 * layers], R, steps=6)
        s.gripper(1.0, 10)
        s.move([place[0], place[1], F.TABLE_TOP_Z + 0.10], R, steps=10)
        layers += 1
        s.wait(8)


DEMOS = {
    "newton_pour_water": pour_demo,
    "newton_pour_soup": pour_demo,
    "newton_push_rope": push_rope_demo,
    "newton_whip_rope": whip_rope_demo,
    "newton_fold_cloth_1": fold_demo,
    "newton_fold_cloth_3": fold_demo,
    "newton_fold_tshirt": fold_demo,
}
