"""Scripted top-down pick-and-place demos for the guava rigid tasks in tasks/rigid.py.

An object is carried by the arm already at work while it has reach to spare over where it is and where it goes, else by
the arm with the most to spare (``take``). When no arm reaches both, it is relayed: the arm reaching it sets it down at
the point on the way, clear of the destination, where both arms have the most reach to spare, goes home, and the other
arm takes it on from there."""
from __future__ import annotations

import numpy as np

from deform_guava.demos.rope_demos import close, cur_yaw, go, settle, take, window

HOVER = 0.12


def body_yaw(T) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


def nearest_yaw(s, yaw, period, xy):
    """The yaw equivalent to `yaw` (mod period) inside the active arm's yaw window at `xy` closest to the wrist's
    current yaw, or the window's nearest end when none is inside."""
    lo, hi = window(s, xy)
    y0 = cur_yaw(s)
    c = yaw + period * np.arange(np.ceil((lo - yaw) / period), np.floor((hi - yaw) / period) + 1)
    if c.size:
        return float(c[np.argmin(np.abs(c - y0))])
    return float(np.clip(yaw + period * np.round((y0 - yaw) / period), lo, hi))


def grasp(s, p, yaw=None, hover=HOVER):
    """Open, come down on p (TCP position) with the jaws closing along `yaw`, close until the fingers stop."""
    s.gripper(1.0, 2)
    go(s, [p[0], p[1], p[2] + hover], yaw, steps=20)
    settle(s)
    go(s, [p[0], p[1], p[2]], steps=14)
    s.wait(3)
    settle(s)
    close(s)


def put_down(s, p, yaw=None, above=0.06, up=HOVER):
    """Carry the held object over p (TCP position) at `above`, lower it there, let go and back off."""
    go(s, [s.pos[0], s.pos[1], max(s.pos[2], p[2] + above)], steps=12)
    go(s, [p[0], p[1], p[2] + above], yaw, steps=24)
    settle(s)
    go(s, p, steps=14)
    s.wait(4)
    s.gripper(1.0, 10)
    s.wait(4)
    go(s, [p[0], p[1], p[2] + up], steps=12)


def relay_point(rig, a, b, clear, n=41):
    """The table point on the segment from a to b, at least ``clear`` from b, where the arms reaching a and b both
    have the most reach to spare."""
    a, b = np.asarray(a, dtype=float)[:2], np.asarray(b, dtype=float)[:2]
    i, j = rig.arm_for([a]), rig.arm_for([b])
    pts = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
    pts = pts[np.linalg.norm(pts - b, axis=1) >= clear]
    return pts[int(np.argmax([min(rig.spare_reach(p, i), rig.spare_reach(p, j)) for p in pts]))]


def carry(s, pose, grip_dz, centre, period=None, put_yaw=None, above=0.06, lift=0.10, clear=0.10):
    """Pick an object up (``pose()`` is its world pose now) with a top-down grasp ``grip_dz`` above its centre, its
    jaws along its body yaw mod ``period`` (None: as the wrist is), and set it down with its centre at ``centre``
    (``put_yaw()``, when given, the jaw yaw there), relaying it through the table between the arms, ``clear`` from
    ``centre``, when no arm reaches both ends."""
    rig = s.env.rig
    T = pose()
    a, b = T[:2, 3], np.asarray(centre)[:2]
    if rig.spare_reach([a, b], rig.arm_for([a, b])) < 0:
        mid = relay_point(rig, a, b, clear)
        carry(s, pose, grip_dz, [mid[0], mid[1], T[2, 3] + 0.002], period, lift=lift)
        T = pose()
    take(s, [T[:2, 3], b])
    grasp(s, T[:3, 3] + [0.0, 0.0, grip_dz], None if period is None else nearest_yaw(s, body_yaw(T), period, T[:2, 3]))
    held = s.pos - pose()[:3, 3]
    go(s, s.pos + [0.0, 0.0, lift], steps=12)
    put_down(s, np.asarray(centre, dtype=float) + held, None if put_yaw is None else put_yaw(), above=above)


def cube_stack_reverse_demo(s):
    task = s.env.task
    s.wait(5)
    Ta = task.pose(task.cubeA)
    carry(s, lambda: task.pose(task.cubeB), task.CUBE_B_HALF - 0.015,
          Ta[:3, 3] + [0.0, 0.0, task.CUBE_A_HALF + task.CUBE_B_HALF + 0.004], period=np.pi / 2,
          put_yaw=lambda: nearest_yaw(s, body_yaw(Ta), np.pi / 2, Ta[:2, 3]))
    s.wait(15)


def shell_game_demo(s, peek=0.08, aside=0.15):
    """Lift the cups one by one (by x), each with the arm already at work while it has reach to spare over it
    (``take``), and set each back down until the cube shows; put that cup `aside` (along y, to the side its arm reaches
    better), then pick the cube up and lift it."""
    task, rig = s.env.task, s.env.rig
    half = task.CUP_HALF_Z
    s.wait(5)
    for name in sorted(task.CUPS, key=lambda n: task.pose(task.cup_ents[n])[0, 3]):
        p = task.pose(task.cup_ents[name])[:3, 3] + [0.0, 0.0, half - 0.015]
        take(s, [p])
        grasp(s, p)
        go(s, s.pos + [0.0, 0.0, peek], steps=14)
        s.wait(5)
        if name != task.cover:
            put_down(s, p + [0.0, 0.0, 0.003])
            continue
        to = max((p + [0.0, d, 0.004] for d in (aside, -aside)), key=lambda q: rig.spare_reach(q, s.active))
        put_down(s, to)
        break
    T = task.pose(task.cube)
    take(s, [T[:2, 3]])
    grasp(s, T[:3, 3] + [0.0, 0.0, task.CUBE_HALF - 0.012], nearest_yaw(s, body_yaw(T), np.pi / 2, T[:2, 3]))
    go(s, s.pos + [0.0, 0.0, 0.15], steps=20)
    s.wait(15)


def can_in_bin_demo(s):
    task = s.env.task
    s.wait(5)
    Tb = task.pose(task.bin)
    floor = Tb[2, 3] - task.BIN_SIZE[2] / 2 + task.WALL
    carry(s, lambda: task.pose(task.can), 0.04 - 0.015, [Tb[0, 3], Tb[1, 3], floor + 0.04 + 0.006], above=0.10,
          lift=0.12, clear=0.16)
    s.wait(15)


DEMOS = {
    "genesis_cube_stack_reverse": cube_stack_reverse_demo,
    "genesis_shell_game": shell_game_demo,
    "genesis_can_in_bin": can_in_bin_demo,
}
