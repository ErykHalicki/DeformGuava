"""Scripted pick-move-release demos for the rope tasks in tasks/rope_tasks.py (top-down grasps only)."""
from __future__ import annotations

import numpy as np

from . import franka as F
from .tasks.rope_tasks import TOP

GRASP_Z = TOP + 0.013
HOVER = 0.10


def rope_yaw(points, i):
    """Gripper yaw closing across the rope at vertex i, folded into (-pi/2, pi/2]."""
    j0, j1 = max(i - 2, 0), min(i + 2, len(points) - 1)
    t = points[j1, :2] - points[j0, :2]
    yaw = np.arctan2(t[1], t[0]) + np.pi / 2
    return (yaw + np.pi / 2) % np.pi - np.pi / 2


def pick(s, xy, yaw, z=GRASP_Z, lift=0.04, close_steps=12):
    R = F.down_rotation(yaw)
    s.gripper(1.0, 2)
    s.move([xy[0], xy[1], TOP + HOVER], R, steps=16)
    s.move([xy[0], xy[1], z], R, steps=12)
    s.wait(3)
    close(s, close_steps)
    s.move([xy[0], xy[1], TOP + lift], R, steps=8)
    return R


def close(s, steps=12, max_extra=30):
    """Close the gripper and wait until the fingers stop moving (as the real gripper's grasp call does)."""
    s.gripper(0.0, steps)
    w = s.env.scene.finger_opening()
    for _ in range(max_extra):
        s.wait(1)
        w1 = s.env.scene.finger_opening()
        if abs(w1 - w) < 2e-4:
            break
        w = w1


def release(s, z=None, open_steps=10, up=HOVER):
    if z is not None:
        s.move([s.pos[0], s.pos[1], z], steps=8)
    s.gripper(1.0, open_steps)
    s.move([s.pos[0], s.pos[1], TOP + up], steps=10)


def arc(s, center, radius, a0, a1, z, step_deg=8.0, steps_per=3):
    n = max(int(np.ceil(abs(np.degrees(a1 - a0)) / step_deg)), 1)
    for a in np.linspace(a0, a1, n + 1)[1:]:
        s.move([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a), z], steps=steps_per)


def wrap_post_demo(s, step_deg=100.0, radius=0.095, z=TOP + 0.032, max_cycles=7, i=2):
    """Carry the rope end around the post in arcs of step_deg, regrasping it after each arc."""
    task = s.env.task
    c = task.post_xy
    s.wait(5)
    for _ in range(max_cycles):
        if task.metrics(s.env.scene)["winding_deg"] >= task.min_wind_deg + 40.0:
            break
        p = s.env.scene.positions("rope")
        pick(s, p[i, :2], rope_yaw(p, i), lift=z - TOP)
        a0 = np.arctan2(p[i, 1] - c[1], p[i, 0] - c[0])
        s.move([c[0] + radius * np.cos(a0), c[1] + radius * np.sin(a0), z], steps=6)
        arc(s, c, radius, a0, a0 + np.deg2rad(step_deg), z)
        release(s, z=TOP + 0.02, up=0.06)
    s.move([s.pos[0], s.pos[1], TOP + HOVER], steps=8)
    s.wait(20)


def thread_ring_demo(s, hold_back=0.045, poke=0.025):
    task = s.env.task
    rc = task.ring_c
    s.wait(5)
    p = s.env.scene.positions("rope")
    tip = p[0]
    d = np.array([1.0, 0.0])
    g = tip[:2] - d * hold_back
    yaw = np.pi / 2
    pick(s, g, yaw, lift=0.03)
    s.move([g[0], rc[1], rc[2] + 0.0], steps=12)
    s.move([rc[0] - poke, rc[1], rc[2]], steps=24)
    s.wait(4)
    release(s, up=0.12)
    p = s.env.scene.positions("rope")
    tip = p[0] if p[0, 0] > p[-1, 0] else p[-1]
    g2 = np.array([max(tip[0] - 0.012, rc[0] + 0.024), tip[1]])
    pick(s, g2, yaw, z=max(tip[2] - ROPE_GRIP_DZ, GRASP_Z), lift=rc[2] - TOP)
    s.move([rc[0] + 0.25, rc[1], rc[2]], steps=40)
    release(s, z=TOP + 0.02)
    s.wait(20)


ROPE_GRIP_DZ = 0.003


def place(s, pick_xy, yaw, place_xy, carry_z=TOP + 0.10):
    pick(s, pick_xy, yaw, lift=carry_z - TOP)
    s.move([place_xy[0], place_xy[1], carry_z], steps=20)
    release(s, z=TOP + 0.02)


def separate_ropes_demo(s, half=0.08):
    """Lay each rope straight along the middle of its zone with two pick-and-place moves (quarter points)."""
    task = s.env.task
    s.wait(5)
    zones = {"red_rope": task.zone_red, "blue_rope": task.zone_blue}
    for name in ("blue_rope", "red_rope"):
        lo, hi = zones[name]
        zc = 0.5 * (lo + hi)
        n = len(s.env.scene.positions(name))
        for frac, dx in ((0.25, -half), (0.75, half)):
            p = s.env.scene.positions(name)
            i = int(round(frac * (n - 1)))
            if p[-1, 0] < p[0, 0]:
                i = n - 1 - i
            place(s, p[i, :2], rope_yaw(p, i), zc + np.array([dx, 0.0]))
    s.move([s.pos[0], s.pos[1], TOP + 0.15], steps=8)
    s.wait(15)


def coil_rope_demo(s):
    task = s.env.task
    s.wait(5)
    c = task.target_xy
    r = 0.065
    n = len(s.env.scene.positions("rope"))
    marks = [int(round(k)) for k in np.linspace(2, n - 3, 7)]
    angles = np.deg2rad(-90.0 + np.arange(len(marks)) * 72.0)
    for i, a in zip(marks, angles):
        p = s.env.scene.positions("rope")
        tgt = c + r * np.array([np.cos(a), np.sin(a)])
        place(s, p[i, :2], rope_yaw(p, i), tgt, carry_z=TOP + 0.08)
    s.wait(15)


DEMOS = {
    "genesis_wrap_post": wrap_post_demo,
    "genesis_thread_ring": thread_ring_demo,
    "genesis_separate_ropes": separate_ropes_demo,
    "genesis_coil_rope": coil_rope_demo,
}
