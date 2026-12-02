"""DaXBench Fold-Cloth-1 / Fold-Cloth-3 / Fold-T-shirt with the cloth modelled as a thin MPM plate."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

import newton
import warp as wp

from .. import franka as F
from .. import geometry as G
from .. import materials as M
from ..camera import look_at
from ..scene import DeformableScene, MPMSettings
from .base import InitialRobot, Task, chamfer, daxbench_reward, result

SPACING = 0.004
THICK = 0.012
GOAL_COLOR = (0.15, 0.75, 0.3)


@dataclass
class Fold:
    point: np.ndarray
    normal: np.ndarray
    pick: np.ndarray
    place: np.ndarray


class ClothTask(Task):
    cloth_material = M.CLOTH
    success_distance = 0.014
    video_camera = look_at((0.55, -0.42, 1.30), (0.08, 0.0, 0.82), 42)

    def mpm_settings(self):
        return MPMSettings(voxel_size=0.008, substeps=6, max_active_cells=24576, max_iterations=40)

    def object_names(self):
        return {"cloth": "cloth"}

    def shape_mask(self):
        raise NotImplementedError

    def folds_for(self, rng):
        raise NotImplementedError

    def build(self, scene: DeformableScene, rng):
        half = self.half
        pts = G.sheet_points(self.shape_mask(), (half, half), THICK, SPACING, F.TABLE_TOP_Z)
        yaw = rng.uniform(-0.25, 0.25)
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s], [s, c]])
        self.center = np.array([0.06, 0.0]) + rng.uniform([-0.02, -0.03], [0.02, 0.03])
        rel = pts[:, :2] @ Rz.T
        self.Rz = Rz
        pts = np.concatenate([rel + self.center, pts[:, 2:3] + 0.0005], 1)
        self.rest_xy = pts[:, :2].copy()
        scene.add_particles("cloth", pts, SPACING, self.cloth_material)
        self.folds = self.folds_for(rng)
        self.goal = self._goal_points(self.rest_xy, pts[:, 2])
        self._add_goal_marker(scene)

    def _goal_points(self, xy, z):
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
        zz = F.TABLE_TOP_Z + THICK * (layer + 0.5)
        sub = np.arange(0, len(xy), max(1, len(xy) // 1500))
        return np.concatenate([xy[sub], zz[sub, None]], 1)

    def _add_goal_marker(self, scene):
        pts = self.goal[:, :2]
        hull = ConvexHull(pts)
        loop = pts[hull.vertices]
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        for a, b in zip(loop, np.roll(loop, -1, axis=0)):
            mid = 0.5 * (a + b)
            ln = np.linalg.norm(b - a)
            ang = np.arctan2(b[1] - a[1], b[0] - a[0])
            scene.builder.add_shape_box(
                -1, xform=wp.transform(wp.vec3(mid[0], mid[1], F.TABLE_TOP_Z + 0.0006),
                                       wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(ang))),
                hx=0.5 * ln, hy=0.003, hz=0.0006, cfg=cfg, color=GOAL_COLOR)

    def initial_robot(self, scene, rng):
        R = F.down_rotation(np.pi / 2)
        q = F.ik(np.array([0.2, -0.25, 0.95]) - F.BASE_POS, R, F.HOME_JOINTS, iters=300)
        return InitialRobot(q, F.FINGER_MAX)

    def distance(self, scene):
        p = scene.group_positions("cloth")
        sub = p[:: max(1, len(p) // 1500)]
        return chamfer(sub, self.goal)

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
    name = "newton_fold_cloth_1"
    daxbench_name = "Fold-Cloth-1"
    instruction = "Fold the cloth in half diagonally: pick up the marked corner and place it on the opposite corner."
    half = 0.12
    n_folds = 1

    def shape_mask(self):
        return lambda x, y: (np.abs(x) <= self.half) & (np.abs(y) <= self.half)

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
            tri_c = 0.5 * (c1 + c3)
            folds.append(_make_fold(c1, c3, tri_c))
        return folds


class FoldCloth3(FoldCloth):
    success_distance = 0.022
    name = "newton_fold_cloth_3"
    daxbench_name = "Fold-Cloth-3"
    instruction = "Fold the cloth three times, each time picking up a corner and placing it on the crease."
    n_folds = 3


class FoldTShirt(ClothTask):
    name = "newton_fold_tshirt"
    daxbench_name = "Fold-T-shirt"
    instruction = "Fold the T-shirt: fold in the left sleeve side, then the right sleeve side, then fold the bottom up."
    half = 0.18
    success_distance = 0.025

    def shape_mask(self):
        return lambda x, y: G.tshirt_mask(x, y, 0.36)

    def folds_for(self, rng):
        s = 0.36
        Rz, c = self.Rz, self.center

        def W(p):
            return np.asarray(p, float) @ Rz.T + c

        def N(v):
            return _unit(np.asarray(v, float) @ Rz.T)

        def fold(point, normal, pick):
            p, n = W(point), N(normal)
            pk = W(pick)
            return Fold(p, n, pk, _reflect_point(pk, p, n))

        f1 = fold([-0.12 * s, 0.0], [1.0, 0.0], [-0.46 * s, 0.30 * s])
        f2 = fold([0.12 * s, 0.0], [-1.0, 0.0], [0.46 * s, 0.30 * s])
        f3 = fold([0.0, -0.075 * s], [0.0, 1.0], [0.0, -0.47 * s])
        return [f1, f2, f3]
