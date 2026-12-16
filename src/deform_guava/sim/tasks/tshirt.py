"""Fold-T-shirt on a 0.50 m two-layer FoldNet T-shirt simulated as IPC cloth (libuipc).

Cloth constants follow FoldNet++ (arXiv 2609.12433, App. B.1): 70 N/m stretch (E/(1-nu^2) * 2 * thickness),
7e-7 N m bending, 0.2 kg/m^2 areal density (rho * thickness), cloth-table friction 0.5 and self friction 1.0 (IPC takes
the geometric mean of the two contact coefficients). As in FoldNet++, the closed gripper attaches the cloth vertices
between its pads to the hand: a friction pinch of the 0.5 mm shell between IPC-coupled finger pads does not hold.
The fold is sleeves in and the bottom half up, done side by side (sleeve, then that side's hem corner). Success needs the per-vertex error to the
folded mesh small overall and on each folded part (chamfer alone also passes a crumpled shirt)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

import genesis as gs

from .. import franka as F
from .. import geometry as G
from ..camera import look_at
from ..scene import GenesisScene, SimSettings, to_np
from .base import InitialRobot, Task, chamfer, goal_reward, result

SHIRT = Path(__file__).resolve().parents[1] / "assets" / "shirts" / "foldnet_tshirt_sp_0_w50.obj"
LAYER = 0.0025
DROP = 0.003
SLEEVE_CREASE = 0.15
HEM_CREASE = 0.0
SLEEVE_PICK = 0.05
HEM_PICK = 0.035
CORNER_PICK = 0.035
ZSCALE = 0.4
CENTER = (-0.03, 0.0)
GRIP_YAW = np.pi / 2
HEM_GRIP_YAW = 0.0
GRASP_OPENING = 0.01
FINGER_KP = 2000.0
FINGER_KV = 60.0
FINGER_FORCE = 70.0
GRASP_BOX = (0.012, 0.012, 0.02, 0.016)
GOAL_COLOR = (0.15, 0.75, 0.3)


def _reflect_point(p, f_point, f_normal):
    return p - 2 * float((p - f_point) @ f_normal) * f_normal


class ShirtGrasp:
    """Attaches the shirt vertices between the closed finger pads to the hand (a FoldNet++-style picker grasp).

    The IPC coupler holds them at their offsets to the hand with soft position constraints. They are released before
    the step in which the fingers start opening, so the pads never push on held vertices.
    """

    def __init__(self, cloth, positions):
        self.cloth = cloth
        self.positions = positions
        self.ids: np.ndarray | None = None

    def __call__(self, scene: GenesisScene, closing: bool):
        if closing and self.ids is None and scene.finger_opening() < GRASP_OPENING:
            T = scene.link_pose(scene.tcp_link)
            axis, side, approach = T[:3, 1], T[:3, 0], T[:3, 2]
            rel = self.positions() - T[:3, 3]
            along = rel @ approach
            inside = ((np.abs(rel @ axis) < GRASP_BOX[0]) & (np.abs(rel @ side) < GRASP_BOX[1])
                      & (along > -GRASP_BOX[2]) & (along < GRASP_BOX[3]))
            ids = np.nonzero(inside)[0]
            if len(ids):
                self.ids = ids
                self.cloth.set_vertex_constraints(ids, link=scene.hand)

    def before_step(self, scene: GenesisScene, closing: bool):
        if not closing and self.ids is not None:
            self.cloth.remove_vertex_constraints(self.ids)
            self.ids = None


@dataclass
class ShirtFold:
    point: np.ndarray
    normal: np.ndarray
    pick: np.ndarray
    place: np.ndarray
    pick_vertex: int
    kind: str
    grip_yaw: float = GRIP_YAW


class FoldTShirt(Task):
    name = "genesis_fold_tshirt"
    instruction = "Fold the T-shirt: fold each sleeve in and fold the bottom half up over it."
    success_distance = 0.02
    success_vertex_error = 0.05
    success_region_error = 0.07
    color = (0.90, 0.75, 0.15)
    video_camera = look_at((0.55, -0.62, 1.30), (-0.03, 0.0, 0.80), 40)

    def sim_settings(self):
        return SimSettings(
            substep_dt=0.01, precision="32", robot_urdf=G.panda_urdf_real_fingers(), robot_coup_links=("panda_leftfinger", "panda_rightfinger"),
            robot_coup_type="two_way_soft_constraint", robot_friction=4.0, table_friction=0.25, grip_force=20.0, grip_position=0.002,
            ipc=dict(
                newton_tolerance=1e-1, newton_translation_tolerance=1.0, newton_semi_implicit_enable=False,
                n_linesearch_iterations=8, linear_system_tolerance=1e-3, contact_enable=True, contact_d_hat=0.0005,
                contact_resistance=1e7, constraint_strength_translation=100.0, constraint_strength_rotation=100.0,
                enable_rigid_rigid_contact=True, enable_rigid_ground_contact=False,
            ),
        )

    def material(self):
        return gs.materials.FEM.Cloth(E=6.4e4, nu=0.3, rho=400.0, friction_mu=1.0, thickness=0.0005,
                                      bending_stiffness=7e-7, shear_stiffness=1.0)

    def object_names(self):
        return {"cloth": "T-shirt"}

    def build(self, scene: GenesisScene, rng):
        m = trimesh.load(SHIRT, force="mesh", process=False)
        v = np.asarray(m.vertices, float)
        v[:, :2] -= 0.5 * (v[:, :2].min(0) + v[:, :2].max(0))
        v[:, 2] *= ZSCALE
        self.yaw = yaw = rng.uniform(-0.15, 0.15)
        c, s = np.cos(yaw), np.sin(yaw)
        self.Rz = np.array([[c, -s], [s, c]])
        self.center = np.array(CENTER) + rng.uniform([-0.02, -0.02], [0.02, 0.02])
        xy = v[:, :2] @ self.Rz.T + self.center
        z0 = F.TABLE_TOP_Z + DROP
        mesh = trimesh.Trimesh(np.concatenate([xy, z0 + v[:, 2:]], 1), np.asarray(m.faces), process=False)
        self.cloth = scene.gs.add_entity(
            gs.morphs.Mesh(file=G.cached_obj(mesh, "tshirt"), pos=(0.0, 0.0, 0.0)),
            material=self.material(),
            surface=gs.surfaces.Default(color=self.color, double_sided=True),
        )
        scene.handles.entities["cloth"] = self.cloth
        scene.handles.positions["cloth"] = lambda: to_np(self.cloth.get_verts_pos()).reshape(-1, 3)
        self.rest_xy = xy
        self.folds = self._plan(xy)
        self.goal = self._goal_points(xy, F.TABLE_TOP_Z + 0.002, v[:, 2] > 0.5 * v[:, 2].max())
        hull = ConvexHull(self.goal[:, :2])
        loop = self.goal[hull.vertices, :2]
        scene.add_visual_mesh("goal", G.strip_mesh(np.concatenate([loop, loop[:1]]), F.TABLE_TOP_Z, 0.005, 0.0012),
                              GOAL_COLOR)

    def _local(self, xy):
        return (np.asarray(xy) - self.center) @ self.Rz

    def _world(self, p):
        return np.asarray(p, float) @ self.Rz.T + self.center

    def _plan(self, xy):
        """Per side: fold the sleeve in, then fold that side's hem corner up over it, so the sleeve is pinned under
        the bottom half before it can spring back."""
        loc = self._local(xy)
        hem = loc[:, 0].min()
        half = np.abs(loc[loc[:, 0] < hem + 0.04, 1]).max()
        hem_point, hem_normal = np.array([HEM_CREASE, 0.0]), np.array([1.0, 0.0])
        folds, self.creases = [], []
        for side in (1, -1):
            point, normal = np.array([0.0, side * SLEEVE_CREASE]), np.array([0.0, -side * 1.0])
            self.creases.append((self._world(point), normal @ self.Rz.T))
            reach = (side * loc[:, 1]).max()
            sleeve = loc[side * loc[:, 1] > reach - 0.03].mean(0)
            sleeve[1] = side * (reach - SLEEVE_PICK)
            corner = np.array([hem + HEM_PICK, side * (half - CORNER_PICK)])
            folds += [self._fold(sleeve, point, normal, "sleeve"),
                      self._fold(corner, hem_point, hem_normal, "hem", HEM_GRIP_YAW)]
        self.creases.append((self._world(hem_point), hem_normal @ self.Rz.T))
        return folds

    def _fold(self, pick, point, normal, kind, grip_yaw=GRIP_YAW):
        pick_world = self._world(pick)
        return ShirtFold(self._world(point), normal @ self.Rz.T, pick_world,
                         self._world(_reflect_point(pick, point, normal)),
                         int(np.argmin(np.linalg.norm(self.rest_xy - pick_world, axis=1))), kind, grip_yaw)

    def _goal_points(self, xy, z0, top):
        xy = xy.copy()
        layer = top.astype(int)
        self.regions = np.full(len(xy), -1)
        for i, (point, normal) in enumerate(self.creases):
            d = (xy - point) @ normal
            flip = d < 0
            self.regions[flip & (self.regions < 0)] = i
            if flip.any() and (~flip).any():
                top_stay = layer[~flip].max()
                top_flip = layer[flip].max()
                layer[flip] = top_stay + 1 + (top_flip - layer[flip])
            xy[flip] = xy[flip] - 2 * d[flip, None] * normal
        return np.concatenate([xy, (z0 + LAYER * layer)[:, None]], 1)

    def after_reset(self, scene: GenesisScene):
        scene.grasp_handler = ShirtGrasp(self.cloth, lambda: scene.positions("cloth"))
        scene.franka.set_dofs_kp(np.full(2, FINGER_KP), scene.fingers)
        scene.franka.set_dofs_kv(np.full(2, FINGER_KV), scene.fingers)
        scene.franka.set_dofs_force_range(np.full(2, -FINGER_FORCE), np.full(2, FINGER_FORCE), scene.fingers)

    def initial_robot(self, scene, rng):
        q = F.ik(np.array([0.1, 0.0, 1.0]) - F.BASE_POS, F.down_rotation(0.0), F.HOME_JOINTS, iters=300)
        return InitialRobot(q, F.FINGER_MAX)

    def distance(self, scene):
        return chamfer(scene.positions("cloth"), self.goal)

    def _vertex_errors(self, scene):
        """Distance of each shirt vertex to where the fold sequence puts it, after removing the shirt's mean slide on
        the table (chamfer alone passes a crumpled shirt; the slide is checked through chamfer to the goal spot)."""
        d = scene.positions("cloth") - self.goal
        shift = d[:, :2].mean(0)
        d[:, :2] -= shift
        return np.linalg.norm(d, axis=1), shift

    def vertex_error(self, scene):
        return float(self._vertex_errors(scene)[0].mean())

    def region_errors(self, scene):
        """Mean vertex error of the part each crease folds over (both sleeves, then the bottom half)."""
        err = self._vertex_errors(scene)[0]
        return [float(err[self.regions == i].mean()) for i in range(len(self.creases))]

    def score(self, scene):
        d = self.distance(scene)
        e = self.vertex_error(scene)
        r = self.region_errors(scene)
        p = scene.positions("cloth")
        return result({"folded_onto_goal": e < self.success_vertex_error and d < self.success_distance,
                       "every_fold_done": max(r) < self.success_region_error,
                       "on_table": bool(p[:, 2].max() < 0.9)},
                      {"vertex_error": e, "region_errors": r, "slide": float(np.linalg.norm(self._vertex_errors(scene)[1])),
                       "chamfer_to_goal": d,
                       "goal_reward": goal_reward(d), "footprint_xy": np.ptp(p[:, :2], 0).round(3).tolist()})
