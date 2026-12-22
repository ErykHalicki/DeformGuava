"""Scripted pick-move-release demos for the rope tasks in tasks/rope_tasks.py (top-down grasps only). Strokes go to
the arm with the most reach to spare over them (``Rig.arm_for``): one arm for the whole wiring path, the arm on its
zone's side for each rope of separate_ropes, and for each threading push an arm that can lean its hand away from the
ring (``lean_grasp``). Heights are above the table top. Grasp yaws stay within the active arm's yaw window
(``Arm.yaw_window``, from its joint limits): a window ``w`` is a (lo, hi) pair. A rope grasp opens each finger
``ROPE_OPEN`` from the centre on any arm, enough for the rope and no wider, so the fingers stay clear of what lies
beside it; the fingers then sweep ``finger_reach`` either side of the grasp along their travel. Every grasp is
``GRASP_DZ`` up: the fingertips reach up to 9 mm past the TCP, and lower down they press on the table, whose friction
stops them before they close."""
from __future__ import annotations

import numpy as np

from deform_guava.sim.tasks import rope_layouts as RL

GRASP_DZ = 0.013
HOVER = 0.10
REACH_MARGIN = 0.02
KEEP_SPARE = 0.10
LIFT_CLEAR = 0.05
ROPE_OPEN = 0.022
POST_CLEAR = 0.005
RING_CLEAR = 0.003


def fold(yaw, w):
    """The jaw yaw equivalent to ``yaw`` (mod pi) in the half turn centred on the window ``w``."""
    mid = 0.5 * (w[0] + w[1])
    return (yaw - mid + np.pi / 2) % np.pi + mid - np.pi / 2


def window(s, xy=None, z=GRASP_DZ):
    """The active arm's yaw window at its target position, or ``z`` above the table at ``xy``."""
    p = s.pos if xy is None else np.array([xy[0], xy[1], table_top(s) + z])
    return s.arm.yaw_window(p)


def reach_mask(rig, arm, points, margin=REACH_MARGIN) -> np.ndarray:
    """Which of the points (rows of xy...) the arm reaches with ``margin`` to spare."""
    return np.array([rig.reachable(p, arm, margin) for p in points], dtype=bool)


def switch(s, arm):
    """Send the active arm home if another one takes over, and make ``arm`` the active one."""
    i = s.index(arm)
    if i != s.active:
        s.home()
        s.use(i)


def take(s, points, keep=KEEP_SPARE):
    """Keep the active arm for a stroke over the table points while it has ``keep`` of reach to spare over them, else
    hand over to the arm with the most to spare."""
    if s.env.rig.spare_reach(points, s.active) < keep:
        switch(s, s.env.rig.arm_for(points))


def rope_yaw(points, i, w):
    """Gripper yaw closing across the rope at vertex i, folded into the window ``w``."""
    j0, j1 = max(i - 2, 0), min(i + 2, len(points) - 1)
    t = points[j1, :2] - points[j0, :2]
    return fold(np.arctan2(t[1], t[0]) + np.pi / 2, w)


def table_top(s) -> float:
    return s.env.scene.rig.table_top_z


def down(s, yaw):
    return s.arm.down_rotation(yaw)


def settle(s, tol=0.003, tol_z=0.01, max_steps=30):
    """Wait until the measured TCP reaches the commanded position (the wrist lags on large turns)."""
    a = s.arm
    for _ in range(max_steps):
        e = a.tcp_world(a.measured_q())[:3, 3] - s.pos
        if np.linalg.norm(e[:2]) < tol and abs(e[2]) < tol_z:
            break
        s.wait(1)


def cur_yaw(s):
    if s.yaw is None:
        y = np.arctan2(s.R[1, 0], s.R[0, 0])
        mid = 0.5 * sum(window(s))
        s.yaw = (y - mid + np.pi) % (2.0 * np.pi) + mid - np.pi
    return s.yaw


def go(s, pos, yaw=None, steps=12, max_turn=0.5):
    """Straight move that turns the wrist linearly in yaw, in chunks so the rotation never takes the short way round
    past the wrist limit. A yaw of None keeps the current one if the arm reaches the move with it; the yaw is otherwise
    clipped to the arm's yaw window at ``pos``."""
    y0 = cur_yaw(s)
    if yaw is None and s.can_move(pos, down(s, y0), steps):
        yaw = y0
    else:
        yaw = float(np.clip(y0 if yaw is None else yaw, *s.arm.yaw_window(np.asarray(pos, float))))
    y1 = yaw
    n = max(1, int(np.ceil(abs(y1 - y0) / max_turn)))
    p0, p1 = s.pos.copy(), np.asarray(pos, float)
    for k in range(1, n + 1):
        a = k / n
        s.move(p0 + a * (p1 - p0), down(s, y0 + a * (y1 - y0)), steps=int(np.ceil(steps / n)))
    s.yaw = y1


def finger_reach(arm, opening=ROPE_OPEN):
    """How far the fingers of ``arm``, each ``opening`` from the centre, reach out from the TCP along their travel."""
    return opening + arm.model.finger_depth


def pick(s, xy, yaw, z=GRASP_DZ, lift=0.04, close_steps=12, opening=ROPE_OPEN):
    """Grasp the rope at ``xy`` top-down with the fingers travelling along ``yaw``, each opened ``opening`` (m) from
    the centre, and lift it to ``lift``."""
    top = table_top(s)
    s.gripper(min(1.0, opening / s.arm.model.finger_max), 2)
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
    fingers_still(s, max_extra)


def fingers_still(s, max_steps=30):
    """Step until the active arm's fingers stop moving."""
    w = s.arm.finger_opening()
    for _ in range(max_steps):
        s.wait(1)
        w1 = s.arm.finger_opening()
        if abs(w1 - w) < 2e-4:
            break
        w = w1


def release(s, z=None, open_steps=10, up=HOVER, max_extra=30, rope=None):
    """Open the gripper, wait until the fingers stop moving, and back off to ``up`` above the table. Given the
    ``rope`` it held, the open fingers first centre on it along their travel (the TCP's y axis): a rope its own
    bending presses against one pad would ride up on that pad."""
    top = table_top(s)
    if z is not None:
        s.move([s.pos[0], s.pos[1], top + z], steps=8)
    s.gripper(1.0, open_steps)
    fingers_still(s, max_extra)
    if rope is not None:
        T = s.arm.tcp_world(s.arm.measured_q())
        loc = (s.env.scene.positions(rope) - T[:3, 3]) @ T[:3, :3]
        held = ((np.abs(loc[:, 0]) < 0.02) & (np.abs(loc[:, 1]) < s.arm.model.finger_max + 0.01)
                & (np.abs(loc[:, 2]) < 0.03))
        if held.any():
            off = float(np.mean(loc[held, 1])) * T[:3, 1]
            s.move([s.pos[0] + off[0], s.pos[1] + off[1], s.pos[2]], steps=6)
    s.move([s.pos[0], s.pos[1], top + up], steps=10)


def settle_ropes(s, names, tol=0.003, span=5, max_steps=80):
    """Wait until the ropes ``names`` stop moving, one hanging from the gripper swinging or one let go falling: each
    one's centre moves under ``tol`` over ``span`` control steps."""
    def centres():
        return np.array([s.env.scene.positions(n).mean(0) for n in names])

    hist = [centres()]
    for _ in range(max_steps):
        s.wait(1)
        hist.append(centres())
        if len(hist) > span and np.max(np.linalg.norm(hist[-1] - hist[-1 - span], axis=1)) < tol:
            break


def follow_yaw(s, k, prev, max_step=0.15):
    """Yaw that keeps the fingers closing across the held rope at vertex k (from the rope trailing the grasp), taken
    nearest the previous yaw, rate limited and clipped to the arm's yaw window where it is."""
    p = s.env.scene.positions("rope")
    j = k + 3 if k < len(p) // 2 else k - 3
    t = p[j, :2] - p[k, :2]
    y = np.arctan2(t[1], t[0]) + np.pi / 2
    y += np.pi * np.round((prev - y) / np.pi)
    y = prev + np.clip(y - prev, -max_step, max_step)
    return float(np.clip(y, *window(s)))


def wiring_path(task, p, k, rl=0.05, wrap_deg=200.0, hug=0.5, ds=0.005, reach=0.0):
    """DLO-Lab's wiring path for the grasp at rope vertex k next to the first post: spiral round the first post (in the
    sense that leads away from the rope trailing the grasp) in to radius rl over the first `hug` of the sweep, leave
    along the inner tangent between the posts, then wrap `wrap_deg` round the second post the other way. The fingers
    close across the path, so they point at a post while circling it: rl grows to keep fingers that reach ``reach``
    from the TCP ``POST_CLEAR`` off the posts. Returns xy points spaced about ds."""
    rl = max(rl, task.post_r + reach + POST_CLEAR)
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


def path_yaw(path, i, prev, w):
    """Yaw closing the fingers across the path tangent at point i, nearest the previous yaw, within the window w."""
    d = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
    y = np.arctan2(d[1], d[0]) + np.pi / 2
    y += np.pi * np.round((prev - y) / np.pi)
    return float(np.clip(y, *w))


def wiring_start_yaw(path, y0, w):
    """Equivalent (mod pi) of the grasp yaw y0 that keeps the yaw excursions along the path most centred in the
    window w."""
    best, mid = None, 0.5 * (w[0] + w[1])
    for c in (y0 - np.pi, y0, y0 + np.pi):
        y, lo, hi = c, c, c
        for i in range(len(path)):
            y = path_yaw(path, i, y, (-np.inf, np.inf))
            lo, hi = min(lo, y), max(hi, y)
        cost = max(hi - mid, mid - lo)
        if best is None or cost < best[0]:
            best = (cost, c)
    return best[1]


def clear_yaw(g, yaw, w, centres, radius, half_span, need=POST_CLEAR, step=0.1):
    """The yaw in the window ``w`` nearest ``yaw`` whose fingers, reaching ``half_span`` out along their travel at
    ``g``, clear the discs of ``radius`` about ``centres`` by ``need``, else the clearest one."""
    best = None
    for off in np.arange(0.0, np.pi / 2 + 1e-9, step):
        for y in (yaw + off, yaw - off):
            y = float(np.clip(y, *w))
            clr = footprint_clearance(g, y, centres, half_span) - radius
            if clr >= need:
                return y
            if best is None or clr > best[0]:
                best = (clr, y)
    return best[1]


def wrap_post_demo(s, g=0.015, rl=0.05, wrap_deg=190.0, hug=0.5, z=GRASP_DZ, steps_per=3, blend=0.5):
    """DLO-Lab's wiring-post motion: one grasp near the rope end beside the first post, held for the whole episode,
    leading that end along one low continuous S path through the posts (wiring_path) while the trailing rope follows.
    The grasp turns off square to the rope as far as its fingers need to clear the posts (``clear_yaw``); the wrist
    then follows a blend of the path tangent and the rope trailing the grasp."""
    s.wait(5)
    task = s.env.task
    p = s.env.scene.positions("rope")
    seg = float(np.mean(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    k = int(round(g / seg))
    reach = max(finger_reach(a, task.rope_r) for a in s.env.scene.arms)
    path, _ = wiring_path(task, p, k, rl, wrap_deg, hug, reach=reach)
    switch(s, s.env.rig.arm_for(np.vstack([p[k, :2], path])))
    w = window(s, p[k, :2])
    yaw = wiring_start_yaw(path, rope_yaw(p, k, w), w)
    yaw = clear_yaw(p[k, :2], yaw, w, np.array(list(task.posts.values())), task.post_r, finger_reach(s.arm))
    pick(s, p[k, :2], yaw, lift=z)
    yaw = s.yaw
    top = table_top(s)
    for i, xy in enumerate(path):
        w = window(s, xy, z)
        yp = path_yaw(path, i, yaw, w)
        yr = follow_yaw(s, k, yaw, max_step=0.3)
        yr += np.pi * np.round((yp - yr) / np.pi)
        yaw = float(np.clip(yaw + np.clip(blend * yp + (1 - blend) * yr - yaw, -0.12, 0.12), *w))
        s.move([xy[0], xy[1], top + z], down(s, yaw), steps=steps_per)
        s.yaw = yaw
    s.wait(5)
    s.gripper(1.0, 15)
    s.wait(5)
    go(s, [s.pos[0], s.pos[1], top + HOVER], steps=16)
    s.home()
    s.wait(20)


THREAD_MAX_STROKES = 10


def thread_ring_stroke(task, rope, arm, margin=0.012, tip_goal=0.06, max_push=np.inf):
    """Next stroke of the threading plan as (grasp xy, end xy, side), or None once the end is out past the second ring;
    `side` is the way along the axis (1 or -1) that leads away from the ring the stroke comes nearest.
    The hand passes over the low arches but the TCP must stay `stop` from both ring planes along the threading axis
    for the fingers of `arm` to clear the arches, which splits the axis into three gaps: before the first ring, between
    the rings, past the second ring. The rope is taken in the furthest gap that leaves `margin` to its end, as little
    behind the end (`reach`) as still brings the end into the next gap, and carried to the far side of its gap (poking
    the end through the next ring), or, past the second ring, pulled out to the goal; at most `max_push` along the
    axis per stroke."""
    stop = task.ring_tube + arm.model.finger_half_width + RING_CLEAR
    reach = 2 * stop + margin + task.rope_len / (len(rope) - 1)
    u, c0, S = task.axis[:2], task.ring_cs[0][:2], task.spacing
    a = (rope[:, :2] - c0) @ u
    tip = a[[0, -1]].max()
    if tip >= S + tip_goal:
        return None
    lo, hi = [(lo, hi) for lo, hi in ((-np.inf, -stop), (stop, S - stop), (S + stop, np.inf))
              if tip - margin >= lo][-1]
    ok = np.nonzero((a >= lo) & (a <= hi))[0]
    j = int(ok[np.argmin(np.abs(a[ok] - np.clip(tip - reach, lo, hi)))])
    end = min(hi if np.isfinite(hi) else a[j] + S + tip_goal + 0.03 - tip, a[j] + max_push)
    return rope[j, :2], c0 + end * u, 1 if a[j] - lo < hi - end else -1


def lean_grasp(s, points, yaw, side):
    """The arm and jaw yaw (``yaw`` or its half turn) for a stroke over the table points. On a rig that tilts its
    grasps the hand leans to one side of the finger travel, and the half turn swaps the side: an arm in reach that can
    lean the hand towards ``side`` comes first, then the active arm while it has ``KEEP_SPARE`` of reach to spare,
    then the arm with the most."""
    top, options = table_top(s), []
    for i, arm in enumerate(s.env.scene.arms):
        ws = [arm.yaw_window(np.array([p[0], p[1], top + GRASP_DZ])) for p in points]
        lo, hi = max(w[0] for w in ws), min(w[1] for w in ws)
        spare = s.env.rig.spare_reach(points, i)
        for y in yaw + np.pi * np.arange(-3, 4):
            if lo <= y <= hi:
                clear = -float(arm.down_rotation(y)[:2, 2] @ side) > -1e-6
                keep = i == s.active and spare >= KEEP_SPARE
                options.append((spare > 0, clear, keep, spare, -abs(y - 0.5 * (lo + hi)), i, y))
    return max(options)[-2:]


def settle_rotation(s, R, tol=0.03, max_steps=60):
    """Wait until the measured hand orientation reaches R (the wrist lags far behind on large turns)."""
    a = s.arm
    for _ in range(max_steps):
        Rm = a.eef_world(a.measured_q())[:3, :3]
        if np.arccos(np.clip((np.trace(Rm.T @ R) - 1.0) / 2.0, -1.0, 1.0)) < tol:
            break
        s.wait(1)


def thread_ring_demo(s, carry_z=0.019, max_push=0.10, **stroke):
    """Thread the rope through both rings with top-down grasps closing across the threading axis, a short way
    behind its end: push the end through a ring, regrasp it on the far side, and repeat. Pushes go at most
    `max_push` along the axis; the jaws close across the axis at a yaw the arm holds at both ends of the push, by the
    arm and half turn that lean the hand away from the ring (``lean_grasp``), so the arms hand over between pushes. A
    fresh arm, or one that changes its half turn, turns the jaws before it comes down."""
    task = s.env.task
    u = task.axis[:2]
    across = np.arctan2(u[1], u[0]) + np.pi / 2
    s.wait(5)
    for _ in range(THREAD_MAX_STROKES):
        st = thread_ring_stroke(task, s.env.scene.positions("rope"), s.arm, max_push=max_push, **stroke)
        if st is None:
            break
        arm, yaw = lean_grasp(s, st[:2], across, st[2] * u)
        if arm != s.active:
            switch(s, arm)
        if s.yaw is None or abs(yaw - s.yaw) > 0.5:
            go(s, s.pos, yaw, steps=40)
            settle_rotation(s, down(s, yaw))
        pick(s, st[0], yaw, lift=carry_z)
        s.move([st[1][0], st[1][1], table_top(s) + carry_z], steps=30)
        release(s, z=GRASP_DZ, open_steps=20)
    s.wait(20)


def place(s, pick_xy, yaw, place_xy, carry_z=0.10):
    pick(s, pick_xy, yaw, lift=carry_z)
    s.move([place_xy[0], place_xy[1], table_top(s) + carry_z], steps=20)
    release(s, z=0.02)


def footprint_clearance(g, yaw, blockers, half_span, half_pad=0.012):
    """Distance [m] from the blocker points to the rectangle swept by open fingers reaching ``half_span`` out from g
    along yaw, closing along it."""
    if len(blockers) == 0:
        return np.inf
    c = np.array([np.cos(yaw), np.sin(yaw)])
    d = blockers[:, :2] - np.asarray(g)[:2]
    dx = np.maximum(np.abs(d @ c) - half_span, 0.0)
    dy = np.maximum(np.abs(d @ np.array([-c[1], c[0]])) - half_pad, 0.0)
    return float(np.min(np.hypot(dx, dy)))


def lift_grasp(points, other, reach, w, half_span, near=None, need=0.02, skip=4,
               offsets=(0.0, 0.35, -0.35, 0.7, -0.7)):
    """Vertex and jaw yaw of a top-down grasp whose open fingers clear the other rope and the rest of this rope, at a
    vertex the arm reaches (``reach``, a mask over the vertices) and not on top of the other rope: nearest vertex
    `near` if given, else the one nearest an end, so the rope hangs as a single strand when lifted (jaws across the
    rope preferred). ``half_span`` is how far the open fingers reach out from the grasp along the finger travel. Falls
    back to the clearest grasp; None if no vertex is within reach."""
    n = len(points)
    best, clearest = None, None
    for k in range(2, n - 2):
        if not reach[k]:
            continue
        blockers = np.concatenate([other, points[:max(k - skip, 0)], points[k + skip + 1:]])
        base = rope_yaw(points, k, w)
        for off in offsets:
            yaw = fold(base + off, w)
            clr = footprint_clearance(points[k], yaw, blockers, half_span)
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


def zone_of(task, name):
    return task.zone_red if name == "red_rope" else task.zone_blue


def lay_waypoints(task, name, hang, spec, x0=-0.06, y_in=0.10, max_z=0.33, lift=0.03, end_z=0.03, max_turn=0.09,
                  zone_margin=0.03):
    """Where the arm ``spec`` (``rig.ArmSpec``) carries a rope hanging `hang` below the gripper and how it lays it on
    its zone: (high point above the lay start, touch-down point, lay legs). Each leg descends as far as it runs, so
    the rope is laid out straight instead of piling up: along +x down the middle of the zone, then inwards once the
    zone or the arm's reach runs out. The rope is carried at most ``max_z`` above the table."""
    lo, hi = zone_of(task, name)
    o, top = task.origin, task.top
    sgn = 1.0 if lo[1] > o[1] else -1.0
    y = (hi[1] if sgn > 0 else lo[1]) - sgn * y_in
    bx, by = spec.base_pos[:2]
    reach_x = bx + np.sqrt(max((spec.reach[1] - REACH_MARGIN) ** 2 - (y - by) ** 2, 0.0))
    x0, max_x = o[0] + x0, min(reach_x, hi[0] - zone_margin)
    z0 = top + min(hang + lift, max_z)
    run = min(max_x - x0, z0 - top - end_z)
    legs = [np.array([x0 + run, y, z0 - run])]
    rest = z0 - run - top - end_z
    if rest > 0.01:
        legs.append(np.array([x0 + run, y - sgn * min(rest, max_turn), top + end_z]))
    return np.array([x0, y, top + min(hang + 0.06, max_z)]), np.array([x0, y, z0]), legs


def separate_ropes_demo(s, fixups=8, margin=0.035, min_inside=0.95, drag_z=0.02):
    """With the arm on its zone's side, lift each rope clear of the table (so the other rope slides off it at the
    crossings where it lies on top), by a grasp with reach to spare that lets it hang free below the highest top-down
    grasp the arm holds there (``Arm.lift_height``), carry it over its zone, let it stop swinging and lay it down along
    the zone; the rope lying on top more often goes first. Then, up to ``fixups`` times, once both ropes are at rest,
    drag the part furthest outside its zone of the rope least inside back in along the table, with the arm that best
    reaches the part and where it goes (a drag can pull the other rope out again)."""
    task, scene, rig = s.env.task, s.env.scene, s.env.rig
    top = task.top
    s.wait(5)
    other = {"red_rope": "blue_rope", "blue_rope": "red_rope"}
    n = task.n_verts
    seg = task.rope_len / (n - 1)
    hangs = np.maximum(np.arange(n), n - 1 - np.arange(n)) * seg
    centre = {name: 0.5 * (zone_of(task, name)[0] + zone_of(task, name)[1]) for name in other}
    arm = {name: rig.arm_for([centre[name]]) for name in other}

    def grasp_on(name, near=None, max_hang=np.inf):
        p = scene.positions(name)
        reach = reach_mask(rig, s.active, p, KEEP_SPARE)
        if not reach.any():
            reach = reach_mask(rig, s.active, p)
        if not reach.any():
            return p, None
        if (reach & (hangs <= max_hang)).any():
            reach &= hangs <= max_hang
        return p, lift_grasp(p, scene.positions(other[name]), reach, window(s, p[reach, :2].mean(0)),
                             finger_reach(s.arm), near=near)

    for name in separate_plan(task, scene):
        switch(s, arm[name])
        p = scene.positions(name)
        reach = reach_mask(rig, s.active, p)
        rope_xy = p[reach if reach.any() else slice(None), :2].mean(0)
        height = min(s.arm.lift_height(centre[name]), s.arm.lift_height(rope_xy))
        p, g = grasp_on(name, max_hang=height - LIFT_CLEAR)
        if g is None:
            continue
        k, yaw = g
        hang = hangs[k]
        pick(s, p[k, :2], yaw, lift=0.04)
        high, touch, legs = lay_waypoints(task, name, hang, rig.arms[s.active], max_z=height)
        go(s, [s.pos[0], s.pos[1], high[2]], steps=int(30 + 100 * hang))
        go(s, high, steps=40)
        settle_ropes(s, [name])
        go(s, touch, steps=12)
        for w in legs:
            go(s, w, steps=int(30 + 250 * np.linalg.norm(w - s.pos)))
        release(s, rope=name)
    def outside(name):
        lo, hi = zone_of(task, name)
        p = scene.positions(name)
        return np.linalg.norm(p[:, :2] - np.clip(p[:, :2], lo, hi), axis=1)

    stuck = set()
    for _ in range(fixups):
        settle_ropes(s, list(other))
        left = {name: np.mean(outside(name) <= 0.0) for name in other if name not in stuck}
        left = {name: f for name, f in left.items() if f < min_inside}
        if not left:
            break
        name = min(left, key=left.get)
        lo, hi = zone_of(task, name)
        p = scene.positions(name)
        j = int(np.argmax(outside(name)))
        shift = np.clip(p[j, :2], lo + margin, hi - margin) - p[j, :2]
        switch(s, rig.arm_for([p[j, :2], p[j, :2] + shift]))
        p, g = grasp_on(name, near=int(np.clip(j, 3, n - 4)))
        if g is None or not rig.reachable(p[g[0], :2] + shift, s.active, REACH_MARGIN):
            stuck.add(name)
            continue
        i, yaw = g
        to = p[i, :2] + shift
        pick(s, p[i, :2], yaw, lift=drag_z)
        go(s, [to[0], to[1], top + drag_z], steps=int(20 + 300 * np.linalg.norm(shift)))
        release(s, rope=name)
    s.move([s.pos[0], s.pos[1], top + 0.15], steps=8)
    s.home()
    s.wait(15)


DEMOS = {
    "genesis_wrap_post": wrap_post_demo,
    "genesis_thread_ring": thread_ring_demo,
    "genesis_separate_ropes": separate_ropes_demo,
}
