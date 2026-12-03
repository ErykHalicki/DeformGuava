"""Scripted top-down pick-and-place demos for the guava rigid tasks in tasks/rigid.py."""
from __future__ import annotations

import numpy as np

from .rope_demos import close, cur_yaw, go, settle

HOVER = 0.12


def body_yaw(T) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


def nearest_yaw(s, yaw, period):
    """The yaw equivalent to `yaw` (mod period) closest to the wrist's current yaw."""
    y0 = cur_yaw(s)
    return yaw + period * np.round((y0 - yaw) / period)


def grasp(s, p, yaw=None, hover=HOVER):
    """Open, come down on p (TCP position) with the jaws closing along `yaw`, close until the fingers stop."""
    s.gripper(1.0, 2)
    go(s, [p[0], p[1], p[2] + hover], yaw, steps=20)
    settle(s)
    go(s, [p[0], p[1], p[2]], steps=14)
    s.wait(3)
    settle(s)
    close(s)


def put_down(s, p, above=0.06, up=HOVER):
    """Carry the held object over p (TCP position) at `above`, lower it there, let go and back off."""
    go(s, [s.pos[0], s.pos[1], max(s.pos[2], p[2] + above)], steps=12)
    go(s, [p[0], p[1], p[2] + above], steps=24)
    settle(s)
    go(s, p, steps=14)
    s.wait(4)
    s.gripper(1.0, 10)
    s.wait(4)
    go(s, [p[0], p[1], p[2] + up], steps=12)


def cube_stack_reverse_demo(s):
    task = s.env.task
    s.wait(5)
    Tb = task.pose(task.cubeB)
    grasp(s, Tb[:3, 3] + [0.0, 0.0, task.CUBE_B_HALF - 0.015], nearest_yaw(s, body_yaw(Tb), np.pi / 2))
    held = s.pos - task.pose(task.cubeB)[:3, 3]
    go(s, s.pos + [0.0, 0.0, 0.10], steps=12)
    Ta = task.pose(task.cubeA)
    pa = Ta[:3, 3] + [0.0, 0.0, task.CUBE_A_HALF + task.CUBE_B_HALF + 0.004] + held
    go(s, [s.pos[0], s.pos[1], pa[2] + 0.06], nearest_yaw(s, body_yaw(Ta), np.pi / 2), steps=12)
    put_down(s, pa)
    s.wait(15)


def shell_game_demo(s, peek=0.08, aside=(0.0, -0.15)):
    """Lift the cups one by one (by x) and set each back down until the cube shows; put that cup aside, then pick the
    cube up and lift it."""
    task = s.env.task
    half = task.module._CUP_HALF_Z
    s.wait(5)
    for name in sorted(task.CUPS, key=lambda n: task.pose(task.cup_ents[n])[0, 3]):
        p = task.pose(task.cup_ents[name])[:3, 3] + [0.0, 0.0, half - 0.015]
        grasp(s, p)
        go(s, s.pos + [0.0, 0.0, peek], steps=14)
        s.wait(5)
        if name != task.cover:
            put_down(s, p + [0.0, 0.0, 0.003])
            continue
        put_down(s, p + [aside[0], aside[1], 0.004])
        break
    T = task.pose(task.cube)
    grasp(s, T[:3, 3] + [0.0, 0.0, task.module._CUBE_HALF - 0.012], nearest_yaw(s, body_yaw(T), np.pi / 2))
    go(s, s.pos + [0.0, 0.0, 0.15], steps=20)
    s.wait(15)


def can_in_bin_demo(s):
    task = s.env.task
    s.wait(5)
    T = task.pose(task.can)
    grasp(s, T[:3, 3] + [0.0, 0.0, 0.04 - 0.015])
    held = s.pos - task.pose(task.can)[:3, 3]
    go(s, s.pos + [0.0, 0.0, 0.12], steps=14)
    Tb = task.pose(task.bin)
    floor = Tb[2, 3] - task.module._BIN_SIZE[2] / 2 + task.WALL
    put_down(s, np.array([Tb[0, 3], Tb[1, 3], floor + 0.04 + 0.006]) + held, above=0.10)
    s.wait(15)


DEMOS = {
    "genesis_cube_stack_reverse": cube_stack_reverse_demo,
    "genesis_shell_game": shell_game_demo,
    "genesis_can_in_bin": can_in_bin_demo,
}
