"""Single-arm pick-move-release rope tasks on the DLO-Lab rod: weave two posts, thread a ring, separate two ropes, coil.

Layouts are given relative to the rig's workspace centre on its table top (``origin``), which on the Franka rig is
the table centre."""
from __future__ import annotations

import hashlib

import numpy as np
import trimesh

import genesis as gs
from genesis.engine.solvers.rod_solver import RodMaterial

from .. import geometry as G
from ..scene import GenesisScene, SimSettings, to_np
from . import rope_layouts as RL
from .base import InitialRobot, Task, result

THIN_R = 0.006
ROPE_R = 0.009
ROPE_DZ = ROPE_R + 0.001


def resample(path: np.ndarray, n: int) -> np.ndarray:
    """n points equally spaced in arc length along a polyline."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, path[:, k]) for k in range(path.shape[1])], 1)


def line(a, b, z, n=100):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    xy = a + t * (b - a)
    return np.concatenate([xy, np.full((n, 1), z)], 1)


def winding(points_xy: np.ndarray, center, r_max: float) -> float:
    """Signed angle [rad] swept around `center` by the rope segments whose ends both lie within r_max of it."""
    rel = points_xy - np.asarray(center)[None]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    d = np.diff(ang)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    r = np.linalg.norm(rel, axis=1)
    near = (r[:-1] < r_max) & (r[1:] < r_max)
    return float(np.sum(d[near]))


def turning(points_xy, stride=2):
    """Signed total turning of the rope tangent (rad), from chords spanning `stride` segments."""
    t = points_xy[stride:] - points_xy[:-stride]
    return float(np.sum(np.diff(np.unwrap(np.arctan2(t[:, 1], t[:, 0])))))


def disk_mesh(radius, z, height=0.0015, sections=64):
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    m.apply_translation((0.0, 0.0, z + 0.5 * height))
    return m


def annulus_mesh(r_in, r_out, z, height=0.0015, sections=96):
    m = trimesh.creation.annulus(r_min=r_in, r_max=r_out, height=height, sections=sections)
    m.apply_translation((0.0, 0.0, z + 0.5 * height))
    return m


def mat_mesh(lo, hi, z, height=0.001):
    """Flat filled rectangle whose top is at height z."""
    (x0, y0), (x1, y1) = lo, hi
    box = trimesh.creation.box(extents=(x1 - x0, y1 - y0, height))
    box.apply_translation((0.5 * (x0 + x1), 0.5 * (y0 + y1), z - 0.5 * height))
    return box


def capsule_mjcf(tag: str, radius: float, length: float) -> str:
    """Fixed upright capsule (centre at the origin): the rod solver has a closed-form distance to capsules."""
    xml = (f'<mujoco model="{tag}"><worldbody><body name="{tag}"><geom type="capsule" size="{radius} {0.5 * length}"/>'
           f'</body></worldbody></mujoco>')
    G.MESH_CACHE.mkdir(parents=True, exist_ok=True)
    path = G.MESH_CACHE / f"{tag}_{hashlib.sha1(xml.encode()).hexdigest()[:16]}.xml"
    G.write_once(path, lambda p: p.write_text(xml))
    return str(path)


def ring_mjcf(tag: str, radius: float, tube: float, depth: float, n_seg: int = 32) -> str:
    """Upright ring (axis along world x) sunk `depth` below its centre into the table, so it stands as an arch whose
    opening reaches the table: a capsule chain for collision (capsules below the table dropped), a torus drawn."""
    torus = trimesh.creation.torus(major_radius=radius, minor_radius=tube, major_sections=96, minor_sections=24)
    torus.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    mesh_path = G.cached_obj(torus, tag)
    half = radius * np.tan(np.pi / n_seg) * 1.05
    geoms = []
    for k in range(n_seg):
        th = 2.0 * np.pi * (k + 0.5) / n_seg
        if radius * np.sin(th) + tube + half < -depth:
            continue
        geoms.append(f'<geom type="capsule" size="{tube} {half}" pos="0 {radius * np.cos(th)} {radius * np.sin(th)}" '
                     f'euler="{th} 0 0" group="3" contype="1" conaffinity="1"/>')
    geoms.append(f'<geom type="mesh" mesh="{tag}_vis" contype="0" conaffinity="0" mass="0"/>')
    xml = (f'<mujoco model="{tag}"><compiler angle="radian"/><asset><mesh name="{tag}_vis" file="{mesh_path}"/></asset>'
           f'<worldbody><body name="{tag}">{"".join(geoms)}</body></worldbody></mujoco>')
    G.MESH_CACHE.mkdir(parents=True, exist_ok=True)
    path = G.MESH_CACHE / f"{tag}_{hashlib.sha1(xml.encode()).hexdigest()[:16]}.xml"
    G.write_once(path, lambda p: p.write_text(xml))
    return str(path)


class RopeManipTask(Task):
    """Rope tasks solved by grasping the rope (friction between the fingers), moving it and releasing it."""

    rope_color = (0.85, 0.20, 0.15)
    home = np.array([-0.05, 0.0, 0.20])

    stiffness_scale = 1.0
    max_speed = 2.0

    def sim_settings(self):
        return SimSettings(substep_dt=1e-3, precision="64", table_friction=0.5, grip_position=-0.025,
                           robot_friction=2.0)

    def material(self):
        a = (THIN_R / ROPE_R) ** 4 * self.stiffness_scale
        return RodMaterial(segment_radius=ROPE_R, segment_mass=0.003, K=1e5 * (THIN_R / ROPE_R) ** 2, E=5e4 * a,
                           G=2.5e5 * a, plastic_yield=np.inf, use_inextensible=True, contact_damping_ratio=0.2,
                           max_speed=self.max_speed)

    def _add_named_rope(self, scene: GenesisScene, name: str, path_xyz, color, material=None, n_verts=None):
        verts = resample(np.asarray(path_xyz, float), n_verts or self.n_verts)
        rope = scene.gs.sim.rod_solver.add_rod(vertices=verts, material=material or self.material(),
                                               surface=gs.surfaces.Default(color=tuple(color), roughness=0.6))
        scene.handles.entities[name] = rope
        scene.handles.positions[name] = lambda: to_np(rope.get_pos()).reshape(-1, 3)
        return rope

    n_verts = 41

    def place_origin(self, scene: GenesisScene) -> np.ndarray:
        self.origin = scene.rig.table_point()
        self.top = float(self.origin[2])
        return self.origin

    def initial_robot(self, scene, rng):
        """The first arm over ``home`` pointing down, any other arm at its home joints."""
        arm = scene.arms[0]
        q = arm.ik(self.origin + self.home, arm.down_rotation(0.0), arm.spec.home_joints(), iters=400)
        inits = [InitialRobot(q, arm.model.finger_max)]
        inits += [InitialRobot(a.spec.home_joints(), a.model.finger_max) for a in scene.arms[1:]]
        return inits[0] if len(inits) == 1 else inits

    def distance(self, scene):
        return 0.0

    def reward(self, scene):
        return 0.0


class WrapPost(RopeManipTask):
    """Wiring post after DLO-Lab: lead the rope through two posts into an S, each post inside a bend of opposite sense
    and the middle of the rope between the posts. The layout is DLO-Lab's (posts r 2 cm, h 4 cm on a diagonal, the
    rope lying straight beside the first post) scaled to `spacing` (rope 0.58 m -> 0.41 m), placed on the table by a
    rigid map."""

    name = "genesis_wrap_post"
    instruction = ("Lead the red rope between the green and orange posts into an S shape: bend it around one post on "
                   "one side and around the other post on the other side, with the middle of the rope between the posts.")
    rope_len = 0.40
    n_verts = 54
    stiffness_scale = 0.3
    post_r = 0.02
    post_h = 0.04
    post_friction = 0.0
    spacing = 0.16
    dlo_posts = np.array([[0.28, 0.14], [0.10, 0.275]])
    dlo_start = np.array([0.30, 0.05])
    place_center = np.array([-0.085, 0.03])
    place_deg = -28.0
    wind_radius = 0.07
    min_wind_deg = 165.0
    center_tol = 0.05
    max_rest_h = 0.03
    mean_rest_h = 0.015
    colors = {"green": (0.15, 0.62, 0.25), "orange": (0.96, 0.52, 0.10)}
    video_view = ((0.42, 0.0, 0.60), (-0.04, 0.0, 0.0), 46.0)

    def sim_settings(self):
        s = super().sim_settings()
        s.table_friction = 0.8
        s.rope_grasp = "pin"
        return s

    def layout(self, rng):
        """DLO-Lab coordinates -> table: scale about the post midpoint, rotate, move it to `place_center`, optionally
        mirror across y = 0. The rope start is jittered as in DLO-Lab's randomisation."""
        th = np.deg2rad(self.place_deg + rng.uniform(-8.0, 8.0))
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        R = R * self.spacing / np.linalg.norm(self.dlo_posts[1] - self.dlo_posts[0])
        c = self.place_center + rng.uniform(-0.02, 0.02, 2)
        mid = self.dlo_posts.mean(0)
        flip = np.array([1.0, -1.0 if rng.random() < 0.5 else 1.0])
        to_table = lambda x: self.origin[:2] + flip * (c + (np.asarray(x) - mid) @ R.T)
        start = self.dlo_start + rng.uniform([-0.05, -0.025], [0.05, 0.025])
        d = R @ np.array([1.0, 0.0])
        return to_table(self.dlo_posts), to_table(start), flip * d / np.linalg.norm(d)

    def build(self, scene: GenesisScene, rng):
        self.place_origin(scene)
        posts, start, d = self.layout(rng)
        names = ["green", "orange"] if rng.random() < 0.5 else ["orange", "green"]
        self.posts = dict(zip(names, posts))
        self.first_post = names[0]
        self.mid = posts.mean(0)
        self.axis = (posts[1] - posts[0]) / np.linalg.norm(posts[1] - posts[0])
        self.rope = self._add_named_rope(scene, "rope", line(start, start + self.rope_len * d, self.top + ROPE_DZ),
                                         self.rope_color)
        sunk = 0.02
        zc = self.top + 0.5 * (self.post_h - self.post_r - sunk)
        for k, xy in self.posts.items():
            path = capsule_mjcf(f"post_{k}", self.post_r, self.post_h - self.post_r + sunk)
            ent = scene.gs.add_entity(gs.morphs.MJCF(file=path, pos=(xy[0], xy[1], zc)),
                                      material=gs.materials.Rigid(needs_coup=True, coup_friction=self.post_friction),
                                      surface=gs.surfaces.Default(color=self.colors[k]))
            scene.handles.entities[f"{k}_post"] = ent
            scene.add_visual_mesh(f"{k}_post_base", disk_mesh(self.post_r + 0.012, self.top, 0.004),
                                  tuple(0.65 * np.asarray(self.colors[k])), pos=(xy[0], xy[1], 0.0))

    def object_names(self):
        return {"rope": "red rope", "green_post": "green post", "orange_post": "orange post"}

    def metrics(self, scene):
        p = scene.positions("rope")
        w = {k: float(np.degrees(winding(p[:, :2], xy, self.wind_radius))) for k, xy in self.posts.items()}
        return {"winding_green_deg": w["green"], "winding_orange_deg": w["orange"],
                "center_dist": float(np.linalg.norm(p[len(p) // 2, :2] - self.mid)),
                "post_clearance": float(min(np.linalg.norm(p[:, :2] - xy, axis=1).min() for xy in self.posts.values())
                                        - self.post_r),
                "max_rope_height": float(p[:, 2].max() - self.top),
                "mean_rope_height": float(p[:, 2].mean() - self.top),
                "min_rope_height": float(p[:, 2].min() - self.top)}

    def score(self, scene):
        m = self.metrics(scene)
        wg, wo = m["winding_green_deg"], m["winding_orange_deg"]
        return result({"opposite_bends": wg * wo < 0.0,
                       "around_green": abs(wg) >= self.min_wind_deg,
                       "around_orange": abs(wo) >= self.min_wind_deg,
                       "middle_between_posts": m["center_dist"] < self.center_tol,
                       "clear_of_posts": m["post_clearance"] > 0.0,
                       "rope_resting": (m["max_rope_height"] < self.max_rest_h and m["mean_rope_height"] < self.mean_rest_h
                                        and m["min_rope_height"] > -0.02)}, m)


class ThreadRing(RopeManipTask):
    name = "genesis_thread_ring"
    instruction = ("Thread the end of the blue rope through the yellow ring and then through the green ring, so "
                   "that the rope passes through both rings and its end comes out past the green ring.")
    rope_color = (0.15, 0.35, 0.85)
    ring_colors = ((0.95, 0.75, 0.10), (0.20, 0.70, 0.25))
    rope_len = 0.40
    n_verts = 54
    ring_r = 0.035
    ring_tube = 0.006
    ring_center_h = 0.0
    tip_out = 0.04
    tail_out = 0.04
    video_view = ((0.62, 0.0, 0.62), (-0.02, 0.0, 0.0), 50.0)

    stiffness_scale = 0.3
    table_friction = 0.8

    def sim_settings(self):
        s = super().sim_settings()
        s.table_friction = self.table_friction
        s.rope_grasp = "pin"
        return s

    def build(self, scene: GenesisScene, rng):
        """Two low arches (rings standing half sunk in the table) one behind the other along an axis running left to
        right or right to left in the front view, turned 25-35 degrees so the second ring is nearer the robot; the
        rope lies behind the first ring with its end a few cm short of it, pointing roughly through both rings."""
        origin = self.place_origin(scene)
        phi = rng.choice([-1.0, 1.0]) * (np.pi / 2 + np.deg2rad(rng.uniform(25.0, 35.0)))
        u = np.array([np.cos(phi), np.sin(phi)])
        n = np.array([-u[1], u[0]])
        self.spacing = rng.uniform(0.24, 0.27)
        c0 = origin[:2] + [-0.04 - 0.125 * u[0], 0.08 * u[1]] + rng.uniform(-0.015, 0.015, 2)
        self.axis = np.array([u[0], u[1], 0.0])
        self.ring_cs = [np.array([*(c0 + k * self.spacing * u), self.top + self.ring_center_h]) for k in (0, 1)]
        a = np.deg2rad(rng.uniform(-8.0, 8.0))
        d = np.cos(a) * u + np.sin(a) * n
        tip = c0 - rng.uniform(0.04, 0.07) * u + rng.uniform(-0.008, 0.008) * n
        self._add_named_rope(scene, "rope", line(tip, tip - self.rope_len * d, self.top + ROPE_DZ), self.rope_color)
        self.rope = scene.handles.entities["rope"]
        for k, (c, color) in enumerate(zip(self.ring_cs, self.ring_colors)):
            path = ring_mjcf(f"ring{k}", self.ring_r, self.ring_tube, self.ring_center_h)
            ent = scene.gs.add_entity(gs.morphs.MJCF(file=path, pos=tuple(c), euler=(0.0, 0.0, float(np.degrees(phi)))),
                                      material=gs.materials.Rigid(needs_coup=True, coup_friction=0.3),
                                      surface=gs.surfaces.Default(color=color))
            scene.handles.entities[f"ring{k}"] = ent

    def object_names(self):
        return {"rope": "blue rope", "ring0": "yellow ring", "ring1": "green ring"}

    @staticmethod
    def plane_crossings(points, center, axis):
        """Where the polyline crosses the plane through `center` normal to `axis`: (segment index, distance of the
        crossing point from `center`) per crossing, in order along the polyline."""
        s = (points - np.asarray(center)[None]) @ np.asarray(axis)
        out = []
        for i in np.nonzero(np.sign(s[:-1]) != np.sign(s[1:]))[0]:
            t = s[i] / (s[i] - s[i + 1])
            q = points[i] + t * (points[i + 1] - points[i])
            out.append((int(i), float(np.linalg.norm(q - center))))
        return out

    def metrics(self, scene):
        p = scene.positions("rope")
        inner = self.ring_r - self.ring_tube
        m = {}
        for k, c in enumerate(self.ring_cs):
            hits = self.plane_crossings(p, c, self.axis)
            m[f"ring{k}_crossings"] = len(hits)
            m[f"ring{k}_crossings_inside"] = sum(r < inner for _, r in hits)
            m[f"ring{k}_crossing_index"] = hits[0][0] if len(hits) == 1 else -1
        s0 = (p[[0, -1]] - self.ring_cs[0]) @ self.axis
        s1 = (p[[0, -1]] - self.ring_cs[1]) @ self.axis
        tip = int(np.argmax(s1))
        m["tip_past_green"] = float(s1[tip])
        m["tail_before_yellow"] = float(-s0[1 - tip])
        i0, i1 = m["ring0_crossing_index"], m["ring1_crossing_index"]
        m["in_order"] = bool(i0 >= 0 and i1 >= 0 and (i0 < i1 if tip == 1 else i1 < i0))
        lo, hi = scene.rig.table_bounds()
        m["max_rope_height"] = float(p[:, 2].max() - self.top)
        m["min_rope_height"] = float(p[:, 2].min() - self.top)
        m["on_table"] = bool(np.all((p[:, :2] > lo) & (p[:, :2] < hi)))
        return m

    def score(self, scene):
        m = self.metrics(scene)
        once = all(m[f"ring{k}_crossings"] == 1 and m[f"ring{k}_crossings_inside"] == 1 for k in (0, 1))
        return result({"through_both_rings_once": once,
                       "in_order": m["in_order"],
                       "tip_out_past_green": m["tip_past_green"] > self.tip_out,
                       "tail_before_yellow": m["tail_before_yellow"] > self.tail_out,
                       "resting_on_table": m["on_table"] and m["min_rope_height"] > -0.005
                       and m["max_rope_height"] < self.ring_r}, m)


class SeparateRopes(RopeManipTask):
    name = "genesis_separate_ropes"
    instruction = "Separate the two ropes: put the red rope on the yellow mat and the blue rope on the green mat."
    rope_len = 0.30
    ZONE_RED = (np.array([-0.12, 0.08]), np.array([0.22, 0.30]))
    ZONE_BLUE = (np.array([-0.12, -0.30]), np.array([0.22, -0.08]))
    min_gap = 0.05
    min_inside = 0.9
    stiffness_scale = 0.3
    max_rest_h = 0.04
    layout_bounds = ((-0.14, -0.16), (0.13, 0.16))
    video_view = ((0.62, -0.10, 0.58), (0.04, 0.0, 0.0), 46.0)

    def sim_settings(self):
        s = super().sim_settings()
        s.table_friction = 0.8
        return s

    def build(self, scene: GenesisScene, rng):
        """Two ropes laid out procedurally: the seed picks the layout kind (one crossing, ropes wound with two or
        three crossings alternating over and under, wavy ropes, or one rope stacked over the other at several
        crossings) and whether the ropes reach onto each other's mats; shape, placement and turn come from rng."""
        xy = self.place_origin(scene)[:2]
        self.zone_red = tuple(xy + z for z in self.ZONE_RED)
        self.zone_blue = tuple(xy + z for z in self.ZONE_BLUE)
        seed = int(getattr(rng.bit_generator, "seed_seq").entropy)
        self.kind = RL.KINDS[seed % len(RL.KINDS)]
        self.swap = (seed // len(RL.KINDS) + seed % len(RL.KINDS)) % 2 == 1
        red, blue, self.red_on_top = RL.two_rope_layout(rng, self.kind, self.swap, self.rope_len, ROPE_R,
                                                        self.top + ROPE_DZ, self.layout_bounds)
        red[:, :2] += xy
        blue[:, :2] += xy
        rest = np.zeros((self.n_verts, 3))
        rest[:, 0] = np.linspace(0.0, self.rope_len, self.n_verts)
        self.red = self._add_slack_rope(scene, "red_rope", red, rest, (0.85, 0.15, 0.12))
        self.blue = self._add_slack_rope(scene, "blue_rope", blue, rest, (0.15, 0.30, 0.85))
        z = self.top + 0.001
        scene.add_visual_mesh("yellow_mat", mat_mesh(*self.zone_red, z), (0.95, 0.82, 0.30))
        scene.add_visual_mesh("green_mat", mat_mesh(*self.zone_blue, z), (0.40, 0.72, 0.38))

    def _add_slack_rope(self, scene: GenesisScene, name, path_xyz, rest, color):
        """A rope through path_xyz whose rest shape is straight, so it lies as laid out without springing back."""
        rope = scene.gs.sim.rod_solver.add_rod(vertices=resample(path_xyz, self.n_verts), rest_vertices=rest,
                                               material=self.material(),
                                               surface=gs.surfaces.Default(color=tuple(color), roughness=0.6))
        scene.handles.entities[name] = rope
        scene.handles.positions[name] = lambda: to_np(rope.get_pos()).reshape(-1, 3)
        return rope

    def object_names(self):
        return {"red_rope": "red rope", "blue_rope": "blue rope", "yellow_mat": "yellow mat", "green_mat": "green mat"}

    @staticmethod
    def _inside(p, zone):
        lo, hi = zone
        return float(np.mean(np.all((p[:, :2] >= lo) & (p[:, :2] <= hi), axis=1)))

    def metrics(self, scene):
        r, b = scene.positions("red_rope"), scene.positions("blue_rope")
        gap = float(np.min(np.linalg.norm(r[:, None, :] - b[None, :, :], axis=2))) - 2 * ROPE_R
        z = np.concatenate([r[:, 2], b[:, 2]]) - self.top
        ok = bool(np.all(np.isfinite(z)))
        return {"rope_gap": gap, "red_in_red_zone": self._inside(r, self.zone_red),
                "blue_in_blue_zone": self._inside(b, self.zone_blue),
                "max_rope_z_above_table": float(np.max(z)) if ok else float("inf"),
                "min_rope_z_above_table": float(np.min(z)) if ok else float("-inf")}

    def score(self, scene):
        m = self.metrics(scene)
        return result({"separated": m["rope_gap"] > self.min_gap,
                       "red_in_zone": m["red_in_red_zone"] >= self.min_inside,
                       "blue_in_zone": m["blue_in_blue_zone"] >= self.min_inside,
                       "resting_on_table": m["max_rope_z_above_table"] < self.max_rest_h
                       and m["min_rope_z_above_table"] > 0.0}, m)


class CoilRope(RopeManipTask):
    name = "genesis_coil_rope"
    instruction = "Coil the long red rope inside the green circle so that it makes at least one full loop."
    rope_len = 0.50
    n_verts = 41
    TARGET_XY = np.array([-0.02, 0.15])
    target_r = 0.10
    min_inside = 0.85
    min_turn_deg = 360.0
    video_view = ((0.55, -0.40, 0.50), (-0.02, 0.02, 0.0), 42.0)

    def build(self, scene: GenesisScene, rng):
        self.target_xy = self.place_origin(scene)[:2] + self.TARGET_XY
        a = self.target_xy + np.array([0.075 + rng.uniform(-0.01, 0.01), 0.0])
        b = a + self.rope_len * np.array([0.0, -1.0])
        self._add_named_rope(scene, "rope", line(a, b, self.top + ROPE_DZ), self.rope_color)
        self.rope = scene.handles.entities["rope"]
        scene.add_visual_mesh("target", annulus_mesh(self.target_r - 0.008, self.target_r, self.top + 0.0004),
                              (0.15, 0.70, 0.30), pos=(*self.target_xy, 0.0))

    def object_names(self):
        return {"rope": "red rope", "target": "green circle"}

    def metrics(self, scene):
        p = scene.positions("rope")
        inside = float(np.mean(np.linalg.norm(p[:, :2] - self.target_xy, axis=1) <= self.target_r))
        return {"fraction_inside": inside, "turning_deg": float(np.degrees(abs(turning(p[:, :2]))))}

    def score(self, scene):
        m = self.metrics(scene)
        return result({"inside_circle": m["fraction_inside"] >= self.min_inside,
                       "coiled": m["turning_deg"] >= self.min_turn_deg}, m)
