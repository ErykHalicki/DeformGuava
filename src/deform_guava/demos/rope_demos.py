"""Scripted pick-move-release demos for the rope tasks in tasks/rope_tasks.py (top-down grasps only), driving the
first arm of the rig. Heights are above the table top and ``REACH_X`` is ahead of the task's origin."""
from __future__ import annotations

import numpy as np

from deform_guava.sim.tasks import rope_layouts as RL

GRASP_DZ = 0.013
HOVER = 0.10
REACH_X = 0.12


YAW_MID = 2.33


def rope_yaw(points, i):
    """Gripper yaw closing across the rope at vertex i, taken mod pi into the half turn centred on the wrist's range."""
    j0, j1 = max(i - 2, 0), min(i + 2, len(points) - 1)
    t = points[j1, :2] - points[j0, :2]
    yaw = np.arctan2(t[1], t[0]) + np.pi / 2
    return (yaw - YAW_MID + np.pi / 2) % np.pi + YAW_MID - np.pi / 2


def table_top(s) -> float:
    return s.env.scene.rig.table_top_z


def down(s, yaw):
    return s.arms[0].down_rotation(yaw)


def settle(s, tol=0.003, tol_z=0.01, max_steps=30):
    """Wait until the measured TCP reaches the commanded position (the wrist lags on large turns)."""
    a = s.arms[0]
    for _ in range(max_steps):
        e = a.tcp_world(a.measured_q())[:3, 3] - s.pos
        if np.linalg.norm(e[:2]) < tol and abs(e[2]) < tol_z:
            break
        s.wait(1)


def cur_yaw(s):
    if getattr(s, "yaw", None) is None:
        y = np.arctan2(s.R[1, 0], s.R[0, 0])
        s.yaw = (y - YAW_MID + np.pi) % (2.0 * np.pi) + YAW_MID - np.pi
    return s.yaw


def go(s, pos, yaw=None, steps=12, max_turn=0.5):
    """Straight move that turns the wrist linearly in yaw, in chunks so the rotation never takes the short way round
    past the wrist limit."""
    y0 = cur_yaw(s)
    y1 = y0 if yaw is None else float(yaw)
    n = max(1, int(np.ceil(abs(y1 - y0) / max_turn)))
    p0, p1 = s.pos.copy(), np.asarray(pos, float)
    for k in range(1, n + 1):
        a = k / n
        s.move(p0 + a * (p1 - p0), down(s, y0 + a * (y1 - y0)), steps=int(np.ceil(steps / n)))
    s.yaw = y1


def pick(s, xy, yaw, z=GRASP_DZ, lift=0.04, close_steps=12, open_frac=1.0):
    top = table_top(s)
    s.gripper(open_frac, 2)
    go(s, [xy[0], xy[1], top + HOVER], yaw, steps=16)
    settle(s)
    go(s, [xy[0], xy[1], top + z], steps=12)
    s.wait(3)
    settle(s)
    close(s, close_steps)
    go(s, [xy[0], xy[1], top + lift], steps=8)


def close(s, steps=12, max_extra=30):
    """Close the gripper and wait until the fingers stop moving (as the real gripper's grasp call does)."""
    s.gripper(0.0, steps)
    w = s.arms[0].finger_opening()
    for _ in range(max_extra):
        s.wait(1)
        w1 = s.arms[0].finger_opening()
        if abs(w1 - w) < 2e-4:
            break
        w = w1


def release(s, z=None, open_steps=10, up=HOVER):
    top = table_top(s)
    if z is not None:
        s.move([s.pos[0], s.pos[1], top + z], steps=8)
    s.gripper(1.0, open_steps)
    s.move([s.pos[0], s.pos[1], top + up], steps=10)


def wrist_low(yaw, room=2.8):
    """The equivalent grasp yaw (mod pi) at the low end of the wrist range, leaving the most room to turn CCW."""
    return yaw - np.pi * np.floor((yaw - (YAW_MID - room)) / np.pi)


def follow_yaw(s, k, prev, room=2.8, max_step=0.15):
    """Yaw that keeps the fingers closing across the held rope at vertex k (from the rope trailing the grasp), taken
    nearest the previous yaw, rate limited and clipped to the wrist range."""
    p = s.env.scene.positions("rope")
    j = k + 3 if k < len(p) // 2 else k - 3
    t = p[j, :2] - p[k, :2]
    y = np.arctan2(t[1], t[0]) + np.pi / 2
    y += np.pi * np.round((prev - y) / np.pi)
    y = prev + np.clip(y - prev, -max_step, max_step)
    return float(np.clip(y, YAW_MID - room, YAW_MID + room))


def drag_around(s, center, radius, a0, sweep, k, yaw, z0, z1=None, rise=(0.0, 0.0), room=2.8, follow=True,
                step_deg=6.0, steps_per=3):
    """Drag the rope held at vertex k around `center`, re-aiming the wrist across the trailing rope every step. The
    radius (a number or a (start, end) pair) ramps linearly over the sweep, the height from z0 to z1 over the sweep
    fraction `rise`. Returns the angle swept before the wrist ran out."""
    z1 = z0 if z1 is None else z1
    r0, r1 = (radius, radius) if np.isscalar(radius) else radius
    n = max(int(np.ceil(np.degrees(sweep) / step_deg)), 1)
    done = 0.0
    for da in np.linspace(0.0, sweep, n + 1)[1:]:
        f = np.clip((da / sweep - rise[0]) / max(rise[1] - rise[0], 1e-9), 0.0, 1.0)
        a = a0 + da
        if follow:
            yaw = follow_yaw(s, k, yaw, room)
        r = r0 + (r1 - r0) * da / sweep
        s.move([center[0] + r * np.cos(a), center[1] + r * np.sin(a), z0 + f * (z1 - z0)],
               down(s, yaw), steps=steps_per)
        s.yaw = yaw
        done = da
        if follow and yaw >= YAW_MID + room - 1e-6:
            break
    return done


def wiring_path(task, p, k, rl=0.05, wrap_deg=200.0, hug=0.5, ds=0.005):
    """DLO-Lab's wiring path for the grasp at rope vertex k next to the first post: spiral round the first post (in the
    sense that leads away from the rope trailing the grasp) in to radius rl over the first `hug` of the sweep, leave
    along the inner tangent between the posts, then wrap `wrap_deg` round the second post the other way. Returns xy
    points spaced about ds."""
    c1, c2 = task.posts[task.first_post], task.posts[[n for n in task.posts if n != task.first_post][0]]
    u = (c2 - c1) / np.linalg.norm(c2 - c1)
    t = p[-1, :2] - p[0, :2]
    sg = -1.0 if u[0] * t[1] - u[1] * t[0] < 0 else 1.0
    h = np.arctan2(u[1], u[0]) + sg * np.arcsin(2 * rl / np.linalg.norm(c2 - c1))
    dep, arr = h - sg * np.pi / 2, h + sg * np.pi / 2
    a0 = np.arctan2(*(p[k, :2] - c1)[::-1])
    r0 = float(np.linalg.norm(p[k, :2] - c1))
    sweep = sg * ((sg * (dep - a0)) % (2 * np.pi))
    out = []
    n = max(int(abs(sweep) * (r0 + rl) / 2 / ds), 2)
    for f in np.linspace(0.0, 1.0, n + 1)[1:]:
        r = r0 + (rl - r0) * min(f / hug, 1.0)
        out.append(c1 + r * np.array([np.cos(a0 + f * sweep), np.sin(a0 + f * sweep)]))
    q0, q1 = c1 + rl * np.array([np.cos(dep), np.sin(dep)]), c2 + rl * np.array([np.cos(arr), np.sin(arr)])
    n = max(int(np.linalg.norm(q1 - q0) / ds), 2)
    out += [q0 + f * (q1 - q0) for f in np.linspace(0.0, 1.0, n + 1)[1:]]
    w = -sg * np.deg2rad(wrap_deg)
    n = max(int(abs(w) * rl / ds), 2)
    out += [c2 + rl * np.array([np.cos(arr + f * w), np.sin(arr + f * w)]) for f in np.linspace(0.0, 1.0, n + 1)[1:]]
    return np.array(out), sg


def path_yaw(path, i, prev, room=2.8):
    """Yaw closing the fingers across the path tangent at point i, nearest the previous yaw, within the wrist range."""
    d = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
    y = np.arctan2(d[1], d[0]) + np.pi / 2
    y += np.pi * np.round((prev - y) / np.pi)
    return float(np.clip(y, YAW_MID - room, YAW_MID + room))


def wiring_start_yaw(path, y0):
    """Equivalent (mod pi) of the grasp yaw y0 that keeps the yaw excursions along the path most centred in the
    wrist range."""
    best = None
    for c in (y0 - np.pi, y0, y0 + np.pi):
        y, lo, hi = c, c, c
        for i in range(len(path)):
            y = path_yaw(path, i, y, room=10.0)
            lo, hi = min(lo, y), max(hi, y)
        cost = max(hi - YAW_MID, YAW_MID - lo)
        if best is None or cost < best[0]:
            best = (cost, c)
    return best[1]


def wrap_post_demo(s, g=0.015, rl=0.05, wrap_deg=190.0, hug=0.5, z=0.010, grasp_z=0.010, steps_per=3, blend=0.5):
    """DLO-Lab's wiring-post motion: one grasp near the rope end beside the first post, held for the whole episode,
    leading that end along one low continuous S path through the posts (wiring_path) while the trailing rope follows.
    The wrist follows a blend of the path tangent and the rope trailing the grasp."""
    s.wait(5)
    p = s.env.scene.positions("rope")
    seg = float(np.mean(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    k = int(round(g / seg))
    path, _ = wiring_path(s.env.task, p, k, rl, wrap_deg, hug)
    yaw = wiring_start_yaw(path, rope_yaw(p, k))
    pick(s, p[k, :2], yaw, z=grasp_z, lift=z)
    top, o = table_top(s), s.env.task.origin
    for i, xy in enumerate(path):
        yp = path_yaw(path, i, yaw)
        yr = follow_yaw(s, k, yaw, max_step=0.3)
        yr += np.pi * np.round((yp - yr) / np.pi)
        yaw = float(np.clip(yaw + np.clip(blend * yp + (1 - blend) * yr - yaw, -0.12, 0.12), YAW_MID - 2.8, YAW_MID + 2.8))
        s.move([xy[0], xy[1], top + z], down(s, yaw), steps=steps_per)
        s.yaw = yaw
    s.wait(5)
    s.gripper(1.0, 15)
    s.wait(5)
    go(s, [s.pos[0], s.pos[1], top + HOVER], steps=16)
    go(s, [o[0] - 0.25, o[1], top + 0.25], steps=16)
    s.wait(20)


THREAD_MAX_STROKES = 6


def thread_ring_stroke(task, rope, stop=0.022, reach=0.075, margin=0.012, tip_goal=0.06):
    """Next stroke of the threading plan as (grasp xy, end xy), or None once the end is out past the second ring.
    The hand passes over the low arches but the fingers must stay `stop` from both ring planes along the threading
    axis, which splits the axis into three gaps: before the first ring, between the rings, past the second ring.
    The rope is taken `reach` behind its end in the furthest gap that leaves `margin` to the end and carried to the
    far side of that gap (poking the end through the next ring), or, past the second ring, pulled out to the goal."""
    u, c0, S = task.axis[:2], task.ring_cs[0][:2], task.spacing
    a = (rope[:, :2] - c0) @ u
    tip = a[[0, -1]].max()
    if tip >= S + tip_goal:
        return None
    lo, hi = [(lo, hi) for lo, hi in ((-np.inf, -stop), (stop, S - stop), (S + stop, np.inf))
              if tip - margin >= lo][-1]
    ok = np.nonzero((a >= lo) & (a <= hi))[0]
    j = int(ok[np.argmin(np.abs(a[ok] - np.clip(tip - reach, lo, hi)))])
    end = hi if np.isfinite(hi) else a[j] + S + tip_goal + 0.03 - tip
    return rope[j, :2], c0 + end * u


def settle_rotation(s, R, tol=0.03, max_steps=60):
    """Wait until the measured hand orientation reaches R (the wrist lags far behind on large turns)."""
    a = s.arms[0]
    for _ in range(max_steps):
        Rm = a.eef_world(a.measured_q())[:3, :3]
        if np.arccos(np.clip((np.trace(Rm.T @ R) - 1.0) / 2.0, -1.0, 1.0)) < tol:
            break
        s.wait(1)


def thread_ring_demo(s, grasp_z=0.008, carry_z=0.016, **stroke):
    """Thread the rope through both rings with top-down grasps closing across the threading axis, a short way
    behind its end: push the end through a ring, regrasp it on the far side, and repeat."""
    task = s.env.task
    u = task.axis[:2]
    yaw = (np.arctan2(u[1], u[0]) + np.pi / 2 + 0.4) % np.pi - 0.4
    s.wait(5)
    go(s, s.pos, yaw, steps=40)
    settle_rotation(s, down(s, yaw))
    for _ in range(THREAD_MAX_STROKES):
        st = thread_ring_stroke(task, s.env.scene.positions("rope"), **stroke)
        if st is None:
            break
        pick(s, st[0], yaw, z=grasp_z, lift=carry_z)
        s.move([st[1][0], st[1][1], table_top(s) + carry_z], steps=30)
        release(s, z=grasp_z, open_steps=20)
    s.wait(20)


def place(s, pick_xy, yaw, place_xy, carry_z=0.10):
    pick(s, pick_xy, yaw, lift=carry_z)
    s.move([place_xy[0], place_xy[1], table_top(s) + carry_z], steps=20)
    release(s, z=0.02)


def clear_of(points, i, other, max_x, gap=0.04):
    """The vertex nearest i whose grasp keeps the fingers off the other rope and stays within top-down reach."""
    d = np.min(np.linalg.norm(points[:, None, :2] - other[None, :, :2], axis=2), axis=1)
    ok = np.nonzero((d >= gap) & (points[:, 0] <= max_x))[0]
    return int(ok[np.argmin(np.abs(ok - i))]) if len(ok) else i


def jaw_yaw(yaw):
    """A jaw yaw taken mod pi into the half turn centred on the wrist's range."""
    return (yaw - YAW_MID + np.pi / 2) % np.pi + YAW_MID - np.pi / 2


def footprint_clearance(g, yaw, blockers, half_span=0.055, half_pad=0.012):
    """Distance [m] from the blocker points to the rectangle swept by open fingers closing along yaw at g."""
    if len(blockers) == 0:
        return np.inf
    c = np.array([np.cos(yaw), np.sin(yaw)])
    d = blockers[:, :2] - np.asarray(g)[:2]
    dx = np.maximum(np.abs(d @ c) - half_span, 0.0)
    dy = np.maximum(np.abs(d @ np.array([-c[1], c[0]])) - half_pad, 0.0)
    return float(np.min(np.hypot(dx, dy)))


def lift_grasp(points, other, max_x, near=None, need=0.02, skip=4, offsets=(0.0, 0.35, -0.35, 0.7, -0.7)):
    """Vertex and jaw yaw of a top-down grasp whose open fingers clear the other rope and the rest of this rope, within
    reach (x at most ``max_x``) and not on top of the other rope: nearest vertex `near` if given, else the one nearest
    an end, so the rope hangs as a single strand when lifted (jaws across the rope preferred). Falls back to the
    clearest grasp; None if no vertex is within reach."""
    n = len(points)
    best, clearest = None, None
    for k in range(2, n - 2):
        if points[k, 0] > max_x:
            continue
        blockers = np.concatenate([other, points[:max(k - skip, 0)], points[k + skip + 1:]])
        base = rope_yaw(points, k)
        for off in offsets:
            yaw = jaw_yaw(base + off)
            clr = footprint_clearance(points[k], yaw, blockers)
            cost = (abs(k - near) if near is not None else min(k, n - 1 - k)) + 3.0 * abs(off)
            if clr >= need and (best is None or cost < best[0]):
                best = (cost, k, yaw)
            if clearest is None or clr > clearest[0]:
                clearest = (clr, k, yaw)
    if clearest is None:
        return None
    _, k, yaw = best or clearest
    return k, float(yaw)


def over_count(a, b):
    """Number of crossings of ropes a and b (vertex arrays) at which a lies above b, and the number of crossings."""
    sa, sb = RL.arclen(a[:, :2]), RL.arclen(b[:, :2])
    cr = RL.crossings(a[:, :2], b[:, :2])
    over = sum(np.interp(c[0], sa, a[:, 2]) > np.interp(c[1], sb, b[:, 2]) for c in cr)
    return int(over), len(cr)


def separate_plan(task, scene):
    """The order to move the ropes: the rope lying on top at more crossings first (lifting it drags the other least)."""
    r, b = scene.positions("red_rope"), scene.positions("blue_rope")
    over, n = over_count(r, b)
    return ["red_rope", "blue_rope"] if 2 * over >= n else ["blue_rope", "red_rope"]


def lay_waypoints(task, name, hang, x0=-0.06, y_in=0.10, max_x=REACH_X, max_z=0.33, lift=0.03, end_z=0.03,
                  max_turn=0.09):
    """Where to carry a rope hanging `hang` below the gripper and how to lay it on its zone: (high point above the lay
    start, touch-down point, lay legs). Each leg descends as far as it runs, so the rope is laid out straight instead
    of piling up: along +x down the middle of the zone, then inwards once the reach runs out."""
    lo, hi = task.zone_red if name == "red_rope" else task.zone_blue
    o, top = task.origin, task.top
    sgn = 1.0 if lo[1] > o[1] else -1.0
    y = (hi[1] if sgn > 0 else lo[1]) - sgn * y_in
    x0, max_x = o[0] + x0, o[0] + max_x
    z0 = top + hang + lift
    run = min(max_x - x0, z0 - top - end_z)
    legs = [np.array([x0 + run, y, z0 - run])]
    rest = z0 - run - top - end_z
    if rest > 0.01:
        legs.append(np.array([x0 + run, y - sgn * min(rest, max_turn), top + end_z]))
    return np.array([x0, y, top + min(hang + 0.06, max_z)]), np.array([x0, y, z0]), legs


def separate_ropes_demo(s, fixups=2, margin=0.035, min_inside=0.95, drag_z=0.02):
    """Lift each rope clear of the table (so the other rope slides off it at the crossings where it lies on top),
    carry it over its zone and lay it down along the zone; the rope lying on top more often goes first. Then drag any
    part left outside its zone back in along the table."""
    task, scene = s.env.task, s.env.scene
    max_x, top = task.origin[0] + REACH_X, task.top
    s.wait(5)
    zones = {"red_rope": task.zone_red, "blue_rope": task.zone_blue}
    other = {"red_rope": "blue_rope", "blue_rope": "red_rope"}
    n = task.n_verts
    seg = task.rope_len / (n - 1)
    for name in separate_plan(task, scene):
        p = scene.positions(name)
        g = lift_grasp(p, scene.positions(other[name]), max_x)
        if g is None:
            continue
        k, yaw = g
        hang = max(k, n - 1 - k) * seg
        pick(s, p[k, :2], yaw, lift=0.04)
        high, touch, legs = lay_waypoints(task, name, hang)
        go(s, [s.pos[0], s.pos[1], high[2]], steps=int(30 + 100 * hang))
        go(s, high, steps=40)
        s.wait(10)
        go(s, touch, steps=12)
        for w in legs:
            go(s, w, steps=int(30 + 250 * np.linalg.norm(w - s.pos)))
        release(s)
    for name in separate_plan(task, scene):
        lo, hi = zones[name]
        for _ in range(fixups):
            p = scene.positions(name)
            out = np.linalg.norm(p[:, :2] - np.clip(p[:, :2], lo, hi), axis=1)
            if np.mean(out <= 0.0) >= min_inside:
                break
            j = int(np.argmax(out))
            g = lift_grasp(p, scene.positions(other[name]), max_x, near=int(np.clip(j, 3, n - 4)))
            if g is None:
                break
            i, yaw = g
            shift = np.clip(p[j, :2], lo + margin, hi - margin) - p[j, :2]
            to = np.minimum(p[i, :2] + shift, [max_x, np.inf])
            pick(s, p[i, :2], yaw, lift=drag_z)
            go(s, [to[0], to[1], top + drag_z], steps=int(20 + 300 * np.linalg.norm(shift)))
            release(s)
    s.move([s.pos[0], s.pos[1], top + 0.15], steps=8)
    s.wait(15)


def coil_rope_demo(s, radius=0.06, revs=4.0, z=0.02, open_frac=0.4, room=2.8, follow=True):
    """Drag the rope end around the circle centre; the trailing rope follows it inwards into a coil. The wrist keeps
    the fingers across the rope and the end is regrasped whenever the wrist runs out of range."""
    task = s.env.task
    c, top = task.target_xy, table_top(s)
    s.wait(5)
    p = s.env.scene.positions("rope")
    k = 1 if np.linalg.norm(p[0, :2] - c) <= np.linalg.norm(p[-1, :2] - c) else len(p) - 2
    total, done = 2.0 * np.pi * revs, 0.0
    while done < total - 0.2:
        p = s.env.scene.positions("rope")
        yaw = wrist_low(rope_yaw(p, k), room)
        pick(s, p[k, :2], yaw, lift=z, open_frac=open_frac)
        a0 = np.arctan2(p[k, 1] - c[1], p[k, 0] - c[0])
        go(s, [c[0] + radius * np.cos(a0), c[1] + radius * np.sin(a0), top + z], steps=4)
        done += drag_around(s, c, radius, a0, total - done, k, yaw, top + z, room=room, follow=follow)
        s.wait(2)
        s.gripper(open_frac, 6)
        go(s, [s.pos[0], s.pos[1], top + 0.05], steps=4)
    go(s, [s.pos[0], s.pos[1], top + HOVER], steps=8)
    s.wait(20)


DEMOS = {
    "genesis_wrap_post": wrap_post_demo,
    "genesis_thread_ring": thread_ring_demo,
    "genesis_separate_ropes": separate_ropes_demo,
    "genesis_coil_rope": coil_rope_demo,
}
