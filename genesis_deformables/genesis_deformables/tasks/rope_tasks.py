"""Single-arm pick-move-release rope tasks on the DLO-Lab rod: wrap a post, thread a ring, separate two ropes, coil."""
from __future__ import annotations

import hashlib

import numpy as np
import trimesh

import genesis as gs
from genesis.engine.solvers.rod_solver import RodMaterial

from .. import franka as F
from .. import geometry as G
from ..camera import look_at
from ..scene import GenesisScene, to_np
from .base import InitialRobot, result
from .rope import ROPE_R as THIN_R
from .rope import RopeTask, resample

TOP = F.TABLE_TOP_Z
ROPE_R = 0.009
ROPE_Z = TOP + ROPE_R + 0.001


def line(a, b, n=100, z=ROPE_Z):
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


def disk_mesh(radius, z, height=0.0015, sections=64):
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    m.apply_translation((0.0, 0.0, z + 0.5 * height))
    return m


def annulus_mesh(r_in, r_out, z, height=0.0015, sections=96):
    m = trimesh.creation.annulus(r_min=r_in, r_max=r_out, height=height, sections=sections)
    m.apply_translation((0.0, 0.0, z + 0.5 * height))
    return m


def rect_frame_mesh(lo, hi, z, width=0.008, height=0.0015):
    (x0, y0), (x1, y1) = lo, hi
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
    return G.strip_mesh(pts, z, width, height)


def ring_mjcf(tag: str, radius: float, tube: float, stand_h: float, n_seg: int = 32) -> str:
    """Upright ring (axis along world x) on a stand, origin at the ring centre: capsule chain and box stand for
    collision, a smooth torus and post drawn in their place."""
    torus = trimesh.creation.torus(major_radius=radius, minor_radius=tube, major_sections=96, minor_sections=24)
    torus.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    stand_top = -radius - tube + 0.002
    post = trimesh.creation.cylinder(radius=0.006, height=stand_h, sections=24)
    post.apply_translation((0.0, 0.0, stand_top - 0.5 * stand_h))
    foot = trimesh.creation.box((0.05, 0.08, 0.008))
    foot.apply_translation((0.0, 0.0, stand_top - stand_h + 0.004))
    vis = trimesh.util.concatenate([torus, post, foot])
    mesh_path = G.cached_obj(vis, tag)
    half = radius * np.tan(np.pi / n_seg) * 1.05
    col = 'group="3" contype="1" conaffinity="1"'
    geoms = []
    for k in range(n_seg):
        th = 2.0 * np.pi * (k + 0.5) / n_seg
        geoms.append(f'<geom type="capsule" size="{tube} {half}" pos="0 {radius * np.cos(th)} {radius * np.sin(th)}" '
                     f'euler="{th} 0 0" {col}/>')
    geoms.append(f'<geom type="cylinder" size="0.006 {0.5 * stand_h}" pos="0 0 {stand_top - 0.5 * stand_h}" {col}/>')
    geoms.append(f'<geom type="box" size="0.025 0.04 0.004" pos="0 0 {stand_top - stand_h + 0.004}" {col}/>')
    geoms.append(f'<geom type="mesh" mesh="{tag}_vis" contype="0" conaffinity="0" mass="0"/>')
    xml = (f'<mujoco model="{tag}"><compiler angle="radian"/><asset><mesh name="{tag}_vis" file="{mesh_path}"/></asset>'
           f'<worldbody><body name="{tag}">{"".join(geoms)}</body></worldbody></mujoco>')
    G.MESH_CACHE.mkdir(parents=True, exist_ok=True)
    path = G.MESH_CACHE / f"{tag}_{hashlib.sha1(xml.encode()).hexdigest()[:16]}.xml"
    if not path.exists():
        path.write_text(xml)
    return str(path)


class RopeManipTask(RopeTask):
    """Rope tasks solved by grasping the rope (friction between the fingers), moving it and releasing it."""

    rope_color = (0.85, 0.20, 0.15)
    home = np.array([-0.05, 0.0, TOP + 0.20])

    stiffness_scale = 1.0

    def sim_settings(self):
        s = super().sim_settings()
        s.grip_position = -0.025
        s.robot_friction = 2.0
        return s

    def material(self):
        a = (THIN_R / ROPE_R) ** 4 * self.stiffness_scale
        return RodMaterial(segment_radius=ROPE_R, segment_mass=0.003, K=1e5 * (THIN_R / ROPE_R) ** 2, E=5e4 * a,
                           G=2.5e5 * a, plastic_yield=np.inf, use_inextensible=False, contact_damping_ratio=0.2)

    def _add_named_rope(self, scene: GenesisScene, name: str, path_xyz, color, material=None, n_verts=None):
        verts = resample(np.asarray(path_xyz, float), n_verts or self.n_verts)
        rope = scene.gs.sim.rod_solver.add_rod(vertices=verts, material=material or self.material(),
                                               surface=gs.surfaces.Default(color=tuple(color), roughness=0.6))
        scene.handles.entities[name] = rope
        scene.handles.positions[name] = lambda: to_np(rope.get_pos()).reshape(-1, 3)
        return rope

    n_verts = 41

    def initial_robot(self, scene, rng):
        q = F.ik(self.home - F.BASE_POS, F.down_rotation(0.0), F.HOME_JOINTS, iters=400)
        return InitialRobot(q, F.FINGER_MAX)

    def distance(self, scene):
        return 0.0

    def reward(self, scene):
        return 0.0


class WrapPost(RopeManipTask):
    name = "genesis_wrap_post"
    daxbench_name = ""
    instruction = "Wrap the red rope all the way around the green post."
    rope_len = 0.45
    post_r = 0.025
    post_h = 0.07
    post_xy = np.array([0.02, 0.12])
    wrap_radius = 0.065
    min_wind_deg = 330.0
    video_camera = look_at((0.40, -0.30, 1.30), (0.0, 0.06, 0.80), 42)

    def build(self, scene: GenesisScene, rng):
        self.post_xy = WrapPost.post_xy + rng.uniform(-0.01, 0.01, 2)
        px, py = self.post_xy
        end = np.array([px, py - 0.055])
        d = np.array([-0.3, -1.0]) / np.hypot(0.3, 1.0)
        self._add_named_rope(scene, "rope", line(end, end + self.rope_len * d), self.rope_color)
        self.rope = scene.handles.entities["rope"]
        post = trimesh.creation.cylinder(radius=self.post_r, height=self.post_h, sections=48)
        scene.add_rigid_mesh("post", post, (0.15, 0.62, 0.25), (px, py, TOP + 0.5 * self.post_h), fixed=True,
                             friction=0.5)
        scene.add_visual_mesh("post_base", disk_mesh(self.post_r + 0.012, TOP, 0.004), (0.10, 0.40, 0.16),
                              pos=(px, py, 0.0))

    def object_names(self):
        return {"rope": "red rope", "post": "green post"}

    def metrics(self, scene):
        p = scene.positions("rope")
        w = winding(p[:, :2], self.post_xy, self.wrap_radius)
        return {"winding_deg": float(np.degrees(abs(w))), "max_rope_height": float(p[:, 2].max() - TOP),
                "min_dist_to_post_axis": float(np.min(np.linalg.norm(p[:, :2] - self.post_xy, axis=1)))}

    def score(self, scene):
        m = self.metrics(scene)
        return result({"wrapped": m["winding_deg"] >= self.min_wind_deg,
                       "rope_resting": m["max_rope_height"] < self.post_h + 0.02}, m)


class ThreadRing(RopeManipTask):
    name = "genesis_thread_ring"
    instruction = "Thread the end of the blue cable through the yellow ring so that it comes out on the far side."
    rope_color = (0.15, 0.35, 0.85)
    rope_len = 0.45
    ring_r = 0.036
    ring_tube = 0.008
    ring_center_h = 0.062
    ring_x = 0.12
    video_camera = look_at((0.42, -0.50, 1.12), (0.08, 0.0, 0.84), 40)

    stiffness_scale = 10.0

    def build(self, scene: GenesisScene, rng):
        self.ring_c = np.array([self.ring_x, rng.uniform(-0.01, 0.01), TOP + self.ring_center_h])
        y = self.ring_c[1]
        tip = self.ring_c[0] - 0.09
        self._add_named_rope(scene, "rope", line([tip, y], [tip - self.rope_len, y + 0.03]), self.rope_color)
        self.rope = scene.handles.entities["rope"]
        stand_h = self.ring_center_h - self.ring_r - self.ring_tube + 0.002
        path = ring_mjcf("ring", self.ring_r, self.ring_tube, stand_h)
        ent = scene.gs.add_entity(gs.morphs.MJCF(file=path, pos=tuple(self.ring_c)),
                                  material=gs.materials.Rigid(needs_coup=True, coup_friction=0.3),
                                  surface=gs.surfaces.Default(color=(0.95, 0.75, 0.10)))
        scene.handles.entities["ring"] = ent

    def object_names(self):
        return {"rope": "blue cable", "ring": "yellow ring"}

    def metrics(self, scene):
        p = scene.positions("rope")
        x = p[:, 0] - self.ring_c[0]
        hits = []
        for i in np.nonzero(np.sign(x[:-1]) != np.sign(x[1:]))[0]:
            t = x[i] / (x[i] - x[i + 1])
            q = p[i] + t * (p[i + 1] - p[i])
            hits.append(float(np.linalg.norm(q[1:] - self.ring_c[1:])))
        inside = [h for h in hits if h < self.ring_r - self.ring_tube]
        return {"n_crossings": len(hits), "n_crossings_inside_ring": len(inside),
                "crossing_radius": min(hits) if hits else float("nan"),
                "tip_past_ring": float(max(x[0], x[-1])), "tail_before_ring": float(-min(x[0], x[-1]))}

    def score(self, scene):
        m = self.metrics(scene)
        return result({"through_ring": m["n_crossings_inside_ring"] % 2 == 1 and m["n_crossings"] == 1,
                       "tip_out_far_side": m["tip_past_ring"] > 0.05,
                       "tail_on_near_side": m["tail_before_ring"] > 0.05}, m)


class SeparateRopes(RopeManipTask):
    name = "genesis_separate_ropes"
    instruction = ("Separate the two ropes: put the red rope inside the red-framed area and the blue rope inside the "
                   "blue-framed area.")
    rope_len = 0.30
    zone_red = (np.array([-0.12, 0.08]), np.array([0.22, 0.30]))
    zone_blue = (np.array([-0.12, -0.30]), np.array([0.22, -0.08]))
    min_gap = 0.05
    min_inside = 0.9
    video_camera = look_at((0.62, -0.10, 1.38), (0.04, 0.0, 0.80), 46)

    def build(self, scene: GenesisScene, rng):
        c = np.array([0.05, 0.0]) + rng.uniform(-0.02, 0.02, 2)
        a = np.deg2rad(35.0 + rng.uniform(-8, 8))
        h = 0.5 * self.rope_len
        d1 = np.array([np.cos(a), np.sin(a)])
        d2 = np.array([np.cos(-a), np.sin(-a)])
        self.red = self._add_named_rope(scene, "red_rope", line(c - h * d1, c + h * d1, z=ROPE_Z), (0.85, 0.15, 0.12))
        self.blue = self._add_named_rope(scene, "blue_rope", line(c - h * d2, c + h * d2, z=ROPE_Z + 2 * ROPE_R + 0.001),
                                         (0.15, 0.30, 0.85))
        z = TOP + 0.0004
        scene.add_visual_mesh("red_zone", rect_frame_mesh(*self.zone_red, z), (0.85, 0.35, 0.35))
        scene.add_visual_mesh("blue_zone", rect_frame_mesh(*self.zone_blue, z), (0.35, 0.45, 0.85))

    def object_names(self):
        return {"red_rope": "red rope", "blue_rope": "blue rope"}

    @staticmethod
    def _inside(p, zone):
        lo, hi = zone
        return float(np.mean(np.all((p[:, :2] >= lo) & (p[:, :2] <= hi), axis=1)))

    def metrics(self, scene):
        r, b = scene.positions("red_rope"), scene.positions("blue_rope")
        gap = float(np.min(np.linalg.norm(r[:, None, :] - b[None, :, :], axis=2))) - 2 * ROPE_R
        return {"rope_gap": gap, "red_in_red_zone": self._inside(r, self.zone_red),
                "blue_in_blue_zone": self._inside(b, self.zone_blue)}

    def score(self, scene):
        m = self.metrics(scene)
        return result({"separated": m["rope_gap"] > self.min_gap,
                       "red_in_zone": m["red_in_red_zone"] >= self.min_inside,
                       "blue_in_zone": m["blue_in_blue_zone"] >= self.min_inside}, m)


class CoilRope(RopeManipTask):
    name = "genesis_coil_rope"
    instruction = "Coil the long red rope inside the green circle so that it makes at least one full loop."
    rope_len = 0.75
    n_verts = 61
    target_xy = np.array([0.08, 0.06])
    target_r = 0.10
    min_inside = 0.85
    min_turn_deg = 360.0
    video_camera = look_at((0.60, -0.45, 1.30), (0.04, 0.0, 0.80), 42)

    def build(self, scene: GenesisScene, rng):
        y0 = -0.26 + rng.uniform(-0.01, 0.01)
        self._add_named_rope(scene, "rope", line([-0.30, y0], [-0.30 + self.rope_len, y0 + 0.02]), self.rope_color)
        self.rope = scene.handles.entities["rope"]
        scene.add_visual_mesh("target", annulus_mesh(self.target_r - 0.008, self.target_r, TOP + 0.0004),
                              (0.15, 0.70, 0.30), pos=(*self.target_xy, 0.0))

    def object_names(self):
        return {"rope": "red rope", "target": "green circle"}

    def metrics(self, scene):
        p = scene.positions("rope")
        inside = float(np.mean(np.linalg.norm(p[:, :2] - self.target_xy, axis=1) <= self.target_r))
        w = winding(p[:, :2], self.target_xy, self.target_r + 0.02)
        return {"fraction_inside": inside, "winding_deg": float(np.degrees(abs(w)))}

    def score(self, scene):
        m = self.metrics(scene)
        return result({"inside_circle": m["fraction_inside"] >= self.min_inside,
                       "coiled": m["winding_deg"] >= self.min_turn_deg}, m)
