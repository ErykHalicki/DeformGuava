"""Scripted stand-in for the model: issues guava tool calls computed from privileged scene state, to check that each
task is solvable through guava's tool interface (SAM3 perception, PCA grasp, table-frame moves)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from deform_guava.demos.rope_demos import (REACH_MARGIN, finger_reach, lay_waypoints, lift_grasp, path_yaw,
                                           reach_mask, rope_yaw, separate_plan, wiring_path, wiring_start_yaw, zone_of)
from deform_guava.demos.scripted import _axis_angle
from deform_guava.sim.tasks import pour_mug as M


def table(env, w):
    """World point -> guava's model frame for the first arm: base-frame x and y, z above the table top."""
    B = env.base_to_world()
    p = B[:3, :3].T @ (np.asarray(w, dtype=float) - B[:3, 3])
    p[2] += B[2, 3] - env.rig.table_top_z
    return [round(float(v), 4) for v in p]


def eef(env):
    """World position and rotation of the first arm's end-effector."""
    a = env.scene.arms[0]
    T = a.eef_world(a.measured_q())
    return T[:3, 3].copy(), T[:3, :3].copy()


def down(env, yaw):
    return env.scene.arms[0].down_rotation(yaw)


def window(env, xy, z=0.01):
    """The first arm's yaw window (``Arm.yaw_window``) ``z`` above the table at ``xy``."""
    return env.scene.arms[0].yaw_window(np.array([xy[0], xy[1], env.task.top + z]))


def call(name, **args):
    return {"name": name, "arguments": args}


def pour_mug(env):
    task, scene = env.task, env.scene
    yield call("align", target_name="mug handle", position="top", clearance="small")
    yield call("grasp", target_name="mug handle")
    home = task.grasp_point(scene)
    p, _ = eef(env)
    yield call("move", target_position=table(env, p + [0, 0, 0.10]))
    p, R = eef(env)
    T = task.mug_pose(scene)
    lip = T[:3, :3] @ np.array([-M.CUP_R + 0.5 * M.CUP_WALL, 0.0, M.CUP_H]) + T[:3, 3]
    tilt = 125.0
    rel, axis, sgn = min(((R @ _axis_angle(np.array(e, float), np.deg2rad(sgn * tilt)) @ R.T @ (lip - p), axis, sgn)
                          for axis, e in (("x", [1, 0, 0]), ("y", [0, 1, 0])) for sgn in (1.0, -1.0)),
                         key=lambda c: c[0][2])
    goal = np.array([task.bowl_xy[0], task.bowl_xy[1], task.top + M.BOWL_H + 0.035])
    yield call("move", target_position=table(env, goal - rel))
    for _ in range(5):
        yield call("rotate", angle_deg=sgn * tilt / 5, axis=axis)
    for _ in range(5):
        yield call("rotate", angle_deg=-sgn * tilt / 5, axis=axis)
    yield call("move", target_position=table(env, home + [0, 0, 0.10]))
    yield call("move", target_position=table(env, home + [0, 0, 0.005]))
    yield call("release")


def separate_ropes(env, grasp_z=0.011, budget=30, margin=0.035, min_inside=0.95, lay_moves=3):
    """Lift each rope clear of the table by a grasp near an end whose open fingers miss the other rope, carry it over
    its zone and lay it along the zone by lowering it on a straight slope in short moves, the rope lying on top more
    often first (rope_demos.separate_plan); then, while the call budget lasts, drag any part left outside its zone
    back in."""
    task, scene, rig = env.task, env.scene, env.rig
    top = task.top
    n = task.n_verts
    seg = task.rope_len / (n - 1)
    other = {"red_rope": "blue_rope", "blue_rope": "red_rope"}
    used = 0

    def tool(name, **args):
        nonlocal used
        used += 1
        return call(name, **args)

    def grab(name, near=None):
        p = scene.positions(name)
        reach = reach_mask(rig, 0, p)
        if not reach.any():
            return None
        arm = env.scene.arms[0]
        g = lift_grasp(p, scene.positions(other[name]), reach, window(env, p[reach, :2].mean(0)),
                       finger_reach(arm, arm.model.finger_max), near=near)
        if g is None:
            return None
        k, yaw = g
        _, R = eef(env)
        Mz = R.T @ down(env, yaw)
        a = (np.degrees(np.arctan2(Mz[1, 0], Mz[0, 0])) + 90.0) % 180.0 - 90.0
        if abs(a) > 0.5:
            yield tool("rotate", angle_deg=round(float(a), 2), axis="z")
        v = p[k]
        yield tool("move", target_position=table(env, [v[0], v[1], top + 0.08]))
        yield tool("move", target_position=table(env, [v[0], v[1], top + grasp_z]))
        yield tool("close_gripper")
        return k, v

    for name in separate_plan(task, scene):
        g = yield from grab(name)
        if g is None:
            continue
        k, v = g
        hang = max(k, n - 1 - k) * seg
        high, touch, legs = lay_waypoints(task, name, hang, rig.arms[0])
        slope = [touch + (legs[0] - touch) * i / lay_moves for i in range(1, lay_moves + 1)]
        yield tool("move", target_position=table(env, [v[0], v[1], high[2]]))
        for w in [high, touch] + slope + legs[1:]:
            yield tool("move", target_position=table(env, w))
        yield tool("release")
    for name in separate_plan(task, scene):
        lo, hi = zone_of(task, name)
        while used + 6 <= budget:
            p = scene.positions(name)
            out = np.linalg.norm(p[:, :2] - np.clip(p[:, :2], lo, hi), axis=1)
            if np.mean(out <= 0.0) >= min_inside:
                break
            j = int(np.argmax(out))
            shift = np.clip(p[j, :2], lo + margin, hi - margin) - p[j, :2]
            g = yield from grab(name, near=int(np.clip(j, 3, n - 4)))
            if g is None:
                break
            to = g[1][:2] + shift
            if not rig.reachable(to, 0, REACH_MARGIN):
                yield tool("release")
                break
            yield tool("move", target_position=table(env, [to[0], to[1], top + 0.02]))
            yield tool("release")


def thread_ring(env, grasp_z=0.008, carry_z=0.016, budget=30, max_closes=2):
    """Strokes from thread_ring_stroke. close_gripper can report a grasp before the fingers squeeze the rope; when the
    fingers are not yet gripping, close again."""
    from deform_guava.demos.rope_demos import thread_ring_stroke
    task, scene = env.task, env.scene
    u = task.axis[:2]
    _, R = eef(env)
    M = R.T @ down(env, np.arctan2(u[1], u[0]) + np.pi / 2)
    a = (np.degrees(np.arctan2(M[1, 0], M[0, 0])) + 90.0) % 180.0 - 90.0
    yield call("rotate", angle_deg=round(float(a), 2), axis="z")
    used = 1
    while used + 5 <= budget:
        st = thread_ring_stroke(task, scene.positions("rope"))
        if st is None:
            break
        (gx, gy), (ex, ey) = st
        yield call("move", target_position=table(env, [gx, gy, task.top + 0.10]))
        yield call("move", target_position=table(env, [gx, gy, task.top + grasp_z]))
        yield call("close_gripper")
        used += 3
        for _ in range(max_closes - 1):
            if scene.arms[0].finger_mode == "force" or used + 3 > budget:
                break
            yield call("close_gripper")
            used += 1
        yield call("move", target_position=table(env, [ex, ey, task.top + carry_z]))
        yield call("release")
        used += 2


def fold_tshirt(env, arc_points=6, arc_height=0.8, min_height=0.04, overshoot=0.025):
    task, scene = env.task, env.scene
    table_top = scene.rig.table_top_z

    def top(xy):
        p = scene.positions("cloth")
        near = np.linalg.norm(p[:, :2] - xy, axis=1) < 0.02
        return max(table_top, float(p[near, 2].max())) if near.any() else table_top

    for f in task.folds:
        pick, place = scene.positions("cloth")[f.pick_vertex, :2], f.place
        u = (place - pick) / np.linalg.norm(place - pick)
        _, R = eef(env)
        M = R.T @ down(env, task.yaw + f.grip_yaw)
        a = (np.degrees(np.arctan2(M[1, 0], M[0, 0])) + 90.0) % 180.0 - 90.0
        if abs(a) > 0.5:
            yield call("rotate", angle_deg=round(float(a), 2), axis="z")
        z0 = top(pick) + 0.007
        yield call("move", target_position=table(env, [pick[0], pick[1], z0 + 0.07]))
        yield call("move", target_position=table(env, [pick[0], pick[1], z0]))
        yield call("close_gripper")
        end = place + overshoot * u
        z1 = top(end) + 0.02
        c, r = 0.5 * (pick + place), 0.5 * np.linalg.norm(place - pick)
        h = max(arc_height * r, min_height)
        for th in np.linspace(0.0, np.pi, arc_points + 1)[1:]:
            xy = c + np.cos(th) * (pick - c) + overshoot * th / np.pi * u
            yield call("move", target_position=table(env, [xy[0], xy[1], z0 + (z1 - z0) * th / np.pi + h * np.sin(th)]))
        yield call("release")


def wrap_post(env, g=0.015, rl=0.05, wrap_deg=190.0, hug=0.5, n_way=13, grasp_z=0.010, z=0.010, hover=0.12,
              min_turn_deg=12.0):
    """DLO-Lab's wiring-post motion (rope_demos.wiring_path): close across the rope near its end beside the first post,
    then lead it through `n_way` low waypoints along the S path, turning the wrist with the path tangent, and release."""
    task, scene = env.task, env.scene
    p = scene.positions("rope")
    k = int(round(g / float(np.mean(np.linalg.norm(np.diff(p, axis=0), axis=1)))))
    path, _ = wiring_path(task, p, k, rl, wrap_deg, hug, reach=finger_reach(env.scene.arms[0], task.rope_r))
    w = window(env, p[k, :2])
    yaw = wiring_start_yaw(path, rope_yaw(p, k, w), w)
    ys = [yaw]
    for i in range(len(path)):
        ys.append(path_yaw(path, i, ys[-1], window(env, path[i])))
    ys = ys[1:]

    def turn(y):
        _, R = eef(env)
        Mz = R.T @ down(env, y)
        a = float(np.degrees(np.arctan2(Mz[1, 0], Mz[0, 0])))
        if abs(a) > 0.5:
            yield call("rotate", angle_deg=round(a, 2), axis="z")

    yield from turn(yaw)
    yield call("move", target_position=table(env, [p[k, 0], p[k, 1], task.top + hover]))
    yield call("move", target_position=table(env, [p[k, 0], p[k, 1], task.top + grasp_z]))
    yield call("close_gripper")
    cur = yaw
    for i in np.linspace(0, len(path) - 1, n_way + 1)[1:].round().astype(int):
        y = ys[max(i - 2, 0)]
        if abs(np.degrees(y - cur)) > min_turn_deg:
            yield from turn(y)
            cur = y
        yield call("move", target_position=table(env, [path[i, 0], path[i, 1], task.top + z]))
    yield call("release")


def cube_stack_reverse(env):
    """Square the jaws to the green cube and close on it (guava's PCA grasp anchors this cube up to ~1 cm off-centre
    toward the frontview camera, which lands a finger on the cube once it is turned ~30 degrees), then stack it."""
    task = env.task
    Tb = task.pose(task.cubeB)
    _, R = eef(env)
    yaw, cube_yaw = np.arctan2(R[1, 0], R[0, 0]), np.arctan2(Tb[1, 0], Tb[0, 0])
    turn = (cube_yaw - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    yield call("rotate", angle_deg=round(float(-np.degrees(turn)), 2), axis="z")
    top = Tb[:3, 3] + [0, 0, task.CUBE_B_HALF - 0.015]
    yield call("move", target_position=table(env, top + [0, 0, 0.10]))
    yield call("move", target_position=table(env, top))
    yield call("close_gripper")
    p, _ = eef(env)
    held = p - task.pose(task.cubeB)[:3, 3]
    yield call("move", target_position=table(env, p + [0, 0, 0.10]))
    goal = task.pose(task.cubeA)[:3, 3] + [0, 0, task.CUBE_A_HALF + task.CUBE_B_HALF + 0.005] + held
    yield call("move", target_position=table(env, goal + [0, 0, 0.06]))
    yield call("move", target_position=table(env, goal))
    yield call("release")


def shell_game(env, peek=0.08, hover=0.10, aside=(0.0, -0.15)):
    """Lift the identical cups one by one (move over each and close_gripper, since SAM3 cannot tell them apart) and set
    each back down until the cube shows; put that cup aside, then grasp the cube and lift it."""
    task = env.task
    half = task.CUP_HALF_Z
    for name in sorted(task.CUPS, key=lambda n: task.pose(task.cup_ents[n])[0, 3]):
        p = task.pose(task.cup_ents[name])[:3, 3] + [0, 0, half - 0.015]
        yield call("move", target_position=table(env, p + [0, 0, hover]))
        yield call("move", target_position=table(env, p))
        yield call("close_gripper")
        yield call("move", target_position=table(env, p + [0, 0, peek]))
        if name != task.cover:
            yield call("move", target_position=table(env, p + [0, 0, 0.003]))
            yield call("release")
            continue
        q = p + [aside[0], aside[1], 0.0]
        yield call("move", target_position=table(env, q + [0, 0, peek]))
        yield call("move", target_position=table(env, q + [0, 0, 0.004]))
        yield call("release")
        break
    yield call("align", target_name="red cube", position="top", clearance="small")
    yield call("grasp", target_name="red cube")
    p, _ = eef(env)
    yield call("move", target_position=table(env, p + [0, 0, 0.15]))


def can_in_bin(env):
    task = env.task
    yield call("align", target_name="can", position="top", clearance="small")
    yield call("grasp", target_name="can")
    p, _ = eef(env)
    held = p - task.pose(task.can)[:3, 3]
    Tb = task.pose(task.bin)
    floor = Tb[2, 3] - task.BIN_SIZE[2] / 2 + task.WALL
    goal = np.array([Tb[0, 3], Tb[1, 3], floor + 0.04 + 0.006]) + held
    yield call("move", target_position=table(env, [p[0], p[1], goal[2] + 0.10]))
    yield call("move", target_position=table(env, goal + [0, 0, 0.10]))
    yield call("move", target_position=table(env, goal))
    yield call("release")


PLANS = {"genesis_pour_mug": pour_mug, "genesis_cube_stack_reverse": cube_stack_reverse,
         "genesis_can_in_bin": can_in_bin, "genesis_shell_game": shell_game,
         "genesis_separate_ropes": separate_ropes, "genesis_thread_ring": thread_ring,
         "genesis_fold_tshirt": fold_tshirt, "genesis_wrap_post": wrap_post}


class OracleClient:
    """Duck-types the parts of openai.OpenAI that guava's episode loop uses."""

    def __init__(self, engine, task_name: str, model: str = "oracle"):
        self.engine, self.task_name, self.plan, self.plan_scene = engine, task_name, None, None
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=model)]))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **_):
        scene = getattr(self.engine.env, "scene", None)
        if self.plan is None or scene is not self.plan_scene:
            self.plan, self.plan_scene = PLANS[self.task_name](self.engine.env), scene
        step = next(self.plan, None)
        if step is None:
            text = "<think>oracle plan finished</think>\n\nTask complete."
        else:
            text = f"<think>oracle</think>\n\n<tool_call>{json.dumps(step)}</tool_call>"
        msg = SimpleNamespace(content=text)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)
