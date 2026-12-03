"""DaXBench Fold-Cloth-1 / Fold-Cloth-3 on Genesis PBD cloth."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

import genesis as gs

from .. import franka as F
from .. import geometry as G
from ..camera import look_at
from ..scene import GenesisScene, SimSettings, to_np
from .base import InitialRobot, Task, chamfer, daxbench_reward, result

SPACING = 0.008
PARTICLE = 0.008
LAYER = 0.006
GOAL_COLOR = (0.15, 0.75, 0.3)


@dataclass
class Fold:
    point: np.ndarray
    normal: np.ndarray
    pick: np.ndarray
    place: np.ndarray


class ClothGrasp:
    """Pins the cloth particles between the finger pads to the hand while the gripper is closed on them."""

    def __init__(self, cloth, positions):
        self.cloth = cloth
        self.positions = positions
        self.ids: np.ndarray | None = None

    def __call__(self, scene: GenesisScene, closing: bool):
        if closing and self.ids is None and scene.finger_opening() < 0.01:
            T = scene.link_pose(scene.tcp_link)
            axis = to_np(scene.left_finger.get_pos()).reshape(-1) - to_np(scene.right_finger.get_pos()).reshape(-1)
            axis /= np.linalg.norm(axis)
            approach = T[:3, 2]
            side = np.cross(approach, axis)
            rel = self.positions() - T[:3, 3]
            inside = (np.abs(rel @ axis) < 0.015) & (np.abs(rel @ side) < 0.015) & (np.abs(rel @ approach) < 0.02)
            ids = np.nonzero(inside)[0]
            if len(ids):
                self.ids = ids
                self.cloth.fix_particles_to_link(scene.hand.idx, particles_idx_local=ids)
        elif not closing and self.ids is not None and scene.finger_mode == "position":
            self.cloth.release_particles(self.ids)
            self.ids = None


class ClothTask(Task):
    particles = True
    success_distance = 0.014
    video_camera = look_at((0.76, -0.52, 1.30), (0.06, 0.0, 0.80), 38)
    color = (0.20, 0.45, 0.80)

    def sim_settings(self):
        return SimSettings(substep_dt=1e-3, precision="32", pbd_particle_size=PARTICLE, table_friction=0.8,
                           robot_coupled=False)

    def material(self):
        return gs.materials.PBD.Cloth(rho=1.0, static_friction=0.6, kinetic_friction=0.5, bending_compliance=1e-1)

    def object_names(self):
        return {"cloth": "cloth"}

    def shape_mask(self):
        raise NotImplementedError

    def folds_for(self, rng):
        raise NotImplementedError

    def build(self, scene: GenesisScene, rng):
        half = self.half
        verts, faces = G.sheet_mesh(self.shape_mask(), (half, half), SPACING)
        yaw = rng.uniform(-0.25, 0.25)
        c, s = np.cos(yaw), np.sin(yaw)
        self.Rz = np.array([[c, -s], [s, c]])
        self.center = np.array([0.06, 0.0]) + rng.uniform([-0.02, -0.03], [0.02, 0.03])
        xy = verts[:, :2] @ self.Rz.T + self.center
        self.rest_xy = xy
        z0 = F.TABLE_TOP_Z + 0.5 * PARTICLE + 0.001
        mesh = trimesh.Trimesh(np.concatenate([xy, np.full((len(xy), 1), z0)], 1), faces, process=False)
        self.cloth = scene.gs.add_entity(
            gs.morphs.Mesh(file=G.cached_obj(mesh, "cloth"), pos=(0.0, 0.0, 0.0)),
            material=self.material(),
            surface=gs.surfaces.Default(color=self.color),
        )
        scene.handles.entities["cloth"] = self.cloth
        scene.handles.positions["cloth"] = lambda: to_np(self.cloth.get_particles_pos()).reshape(-1, 3)
        self.folds = self.folds_for(rng)
        self.goal = self._goal_points(xy, z0)
        hull = ConvexHull(self.goal[:, :2])
        loop = self.goal[hull.vertices, :2]
        scene.add_visual_mesh("goal", G.strip_mesh(np.concatenate([loop, loop[:1]]), F.TABLE_TOP_Z, 0.005, 0.0012),
                              GOAL_COLOR)

    def after_reset(self, scene: GenesisScene):
        scene.grasp_handler = ClothGrasp(self.cloth, lambda: scene.positions("cloth"))

    def _goal_points(self, xy, z0):
        xy = xy.copy()
        layer = np.zeros(len(xy), dtype=int)
        for f in self.folds:
            d = (xy - f.point) @ f.normal
            flip = d < 0
            if flip.any() and (~flip).any():
                top_stay = layer[~flip].max()
                top_flip = layer[flip].max()
                layer[flip] = top_stay + 1 + (top_flip - layer[flip])
            xy[flip] = xy[flip] - 2 * d[flip, None] * f.normal
        zz = z0 + LAYER * layer
        return np.concatenate([xy, zz[:, None]], 1)

    def initial_robot(self, scene, rng):
        R = F.down_rotation(np.pi / 2)
        q = F.ik(np.array([0.2, -0.25, 0.95]) - F.BASE_POS, R, F.HOME_JOINTS, iters=300)
        return InitialRobot(q, F.FINGER_MAX)

    def distance(self, scene):
        return chamfer(scene.positions("cloth"), self.goal)

    def score(self, scene):
        d = self.distance(scene)
        return result({"folded_onto_goal": d < self.success_distance},
                      {"chamfer_to_goal": d, "daxbench_reward": daxbench_reward(d)})


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _reflect_point(p, f_point, f_normal):
    return p - 2 * float((p - f_point) @ f_normal) * f_normal


def _make_fold(corner, target, centroid, inset=0.014):
    """Fold taking `corner` onto `target`: the crease is their perpendicular bisector."""
    point = 0.5 * (corner + target)
    n = _unit(target - corner)
    pick = corner + _unit(centroid - corner) * inset
    return Fold(point, n, pick, _reflect_point(pick, point, n))


class FoldCloth(ClothTask):
    name = "genesis_fold_cloth_1"
    daxbench_name = "Fold-Cloth-1"
    instruction = "Fold the cloth in half diagonally: pick up the marked corner and place it on the opposite corner."
    half = 0.12
    n_folds = 1

    def shape_mask(self):
        return lambda x, y: (np.abs(x) <= self.half + 1e-9) & (np.abs(y) <= self.half + 1e-9)

    def folds_for(self, rng):
        h = self.half
        corners = np.array([[-h, -h], [h, -h], [h, h], [-h, h]]) @ self.Rz.T + self.center
        k = int(rng.integers(4))
        a, b = corners[k], corners[(k + 2) % 4]
        c1, c3 = corners[(k + 1) % 4], corners[(k + 3) % 4]
        folds = [_make_fold(a, b, self.center)]
        if self.n_folds >= 2:
            hyp_mid = 0.5 * (c1 + c3)
            folds.append(_make_fold(b, hyp_mid, 0.5 * (hyp_mid + b)))
        if self.n_folds >= 3:
            folds.append(_make_fold(c1, c3, 0.5 * (c1 + c3)))
        return folds


class FoldCloth3(FoldCloth):
    success_distance = 0.022
    name = "genesis_fold_cloth_3"
    daxbench_name = "Fold-Cloth-3"
    instruction = "Fold the cloth three times, each time picking up a corner and placing it on the crease."
    n_folds = 3
