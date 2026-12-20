"""Fold-T-shirt on a 0.50 m two-layer FoldNet T-shirt simulated as IPC cloth (libuipc).

Cloth constants start from FoldNet++ (arXiv 2609.12433, App. B.1) and move part of the way to cotton jersey. libuipc
reads ``thickness`` as the one-sided contact offset r, so the sheet is 2r = 1 mm thick and weighs rho * 2r =
0.2 kg/m^2. Stretch is E * 2r / (1 - nu^2) = 110 N/m (FoldNet++ 70), in-plane shear 4 N/m, and the hinge bending
coefficient 1e-6 N m is half the flexural rigidity, 2e-6 N m (FoldNet++ 7e-7, KES-measured cotton jersey 6.5e-7 and
shirting 2.6e-6). Bending is elastoplastic (libuipc's strain-plastic discrete shells, swapped in for Genesis's elastic
hinges): fabric bending has a frictional hysteresis (KES 2HB), and its ratio to the rigidity, HB / B, is a yield
curvature of about 55 1/m for both jersey and shirting. On this mesh (hinge height A / 3L about 1.7 mm) that is a
hinge angle of 0.1 rad. A hinge bent further keeps the excess as its new rest angle, so a fold pressed flat stays
folded and a crumpled shirt stays crumpled. With elastic hinges and a flat rest shape a released sleeve fold stores
about 0.7 mJ, enough to stand the 2 g sleeve flap back up. Friction is 0.5 between the cloth and the table and
between the cloth and the finger pads, and 1.0 between cloth layers (IPC takes the geometric mean of the two contact
coefficients). Stickier pads drag the released cloth that lies against the fingertips up with the rising hand and
flip a fresh fold back over its crease. As in FoldNet++, the closed gripper attaches the cloth vertices between its
pads to the hand: a friction pinch of the thin shell between IPC-coupled finger pads does not hold. The solver
tolerances in ``sim_settings`` are part of the cloth model: at looser ones (Newton 0.1, linear 1e-3) one substep of
gravity falls under the stopping threshold, and falling cloth stalls at about a third of free-fall acceleration.
The task runs on the bimanual YAM rig and takes its table, the shirt's spot and the arms from the rig. The fold is
both sleeves in, one per hand, and then the bottom half up with both hands. Success needs the per-vertex error to the
folded mesh small overall and on each folded part (chamfer alone also passes a crumpled shirt)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

import genesis as gs

from .. import geometry as G
from ..scene import Arm, GenesisScene, SimSettings, to_np
from .base import Task, chamfer, goal_reward, result

SHIRT = Path(__file__).resolve().parents[1] / "assets" / "shirts" / "foldnet_tshirt_sp_0_w50.obj"
LAYER = 0.0025
DROP = 0.003
SLEEVE_CREASE = 0.15
HEM_CREASE = 0.0
SLEEVE_PICK = 0.05
HEM_PICK = 0.035
CORNER_PICK = 0.035
ZSCALE = 0.4
GRIP_YAW = np.pi / 2
HEM_GRIP_YAW = 0.0
GRASP_OPENING = 0.01
GRASP_BOX = (0.012, 0.012, 0.02, 0.016)
GOAL_COLOR = (0.15, 0.75, 0.3)
BEND_YIELD = 0.1
BEND_HARDENING = 0.0


def _reflect_point(p, f_point, f_normal):
    return p - 2 * float((p - f_point) @ f_normal) * f_normal


class ShirtGrasp:
    """Attaches the shirt vertices between an arm's closed finger pads to its hand (a FoldNet++-style picker grasp).

    The IPC coupler holds them at their offsets to the hand with soft position constraints. They are released before
    the step in which the fingers start opening, so the pads never push on held vertices. One handler per arm;
    ``held`` is shared between them so no vertex is given to two hands.
    """

    def __init__(self, cloth, positions, held: set):
        self.cloth = cloth
        self.positions = positions
        self.held = held
        self.ids: np.ndarray | None = None

    def __call__(self, arm: Arm, closing: bool):
        if closing and self.ids is None and arm.finger_opening() < GRASP_OPENING:
            T = arm.tcp_pose()
            axis, side, approach = T[:3, 1], T[:3, 0], T[:3, 2]
            rel = self.positions() - T[:3, 3]
            along = rel @ approach
            inside = ((np.abs(rel @ axis) < GRASP_BOX[0]) & (np.abs(rel @ side) < GRASP_BOX[1])
                      & (along > -GRASP_BOX[2]) & (along < GRASP_BOX[3]))
            ids = np.array([i for i in np.nonzero(inside)[0] if i not in self.held], dtype=int)
            if len(ids):
                self.ids = ids
                self.held.update(ids.tolist())
                self.cloth.set_vertex_constraints(ids, link=arm.hand)

    def before_step(self, arm: Arm, closing: bool):
        if not closing and self.ids is not None:
            self.cloth.remove_vertex_constraints(self.ids)
            self.held.difference_update(self.ids.tolist())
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
    rig = "bimanual_yam"
    instruction = "Fold the T-shirt: fold each sleeve in and fold the bottom half up over it."
    success_distance = 0.02
    success_vertex_error = 0.05
    success_region_error = 0.07
    color = (0.58, 0.59, 0.61)

    def sim_settings(self):
        return SimSettings(
            substep_dt=0.01, precision="32", robot_coup_links="fingers",
            robot_coup_type="two_way_soft_constraint", robot_friction=0.25, table_friction=0.25, grip_force=20.0, grip_position=0.002,
            ipc=dict(
                newton_tolerance=2e-2, newton_translation_tolerance=1.0, newton_semi_implicit_enable=False,
                n_linesearch_iterations=8, linear_system_tolerance=1e-4, contact_enable=True, contact_d_hat=0.0005,
                contact_resistance=1e7, constraint_strength_translation=100.0, constraint_strength_rotation=100.0,
                enable_rigid_rigid_contact=True, enable_rigid_ground_contact=False,
            ),
        )

    def material(self):
        return gs.materials.FEM.Cloth(E=1.0e5, nu=0.3, rho=200.0, friction_mu=1.0, thickness=0.0005,
                                      bending_stiffness=1e-6, shear_stiffness=4.0)

    def object_names(self):
        return {"cloth": "T-shirt"}

    def build(self, scene: GenesisScene, rng):
        from genesis.engine.couplers.ipc_coupler import coupler
        from uipc.constitution import StrainPlasticDiscreteShellBending

        class PlasticShellBending(StrainPlasticDiscreteShellBending):
            def apply_to(self, sc, bending_stiffness):
                super().apply_to(sc, bending_stiffness, BEND_YIELD, BEND_HARDENING)

        coupler.DiscreteShellBending = PlasticShellBending
        m = trimesh.load(SHIRT, force="mesh", process=False)
        v = np.asarray(m.vertices, float)
        v[:, :2] -= 0.5 * (v[:, :2].min(0) + v[:, :2].max(0))
        v[:, 2] *= ZSCALE
        self.yaw = yaw = rng.uniform(-0.15, 0.15)
        c, s = np.cos(yaw), np.sin(yaw)
        self.Rz = np.array([[c, -s], [s, c]])
        self.center = np.array(scene.rig.workspace_center) + rng.uniform([-0.02, -0.02], [0.02, 0.02])
        xy = v[:, :2] @ self.Rz.T + self.center
        top = scene.rig.table_top_z
        z0 = top + DROP
        mesh = trimesh.Trimesh(np.concatenate([xy, z0 + v[:, 2:]], 1), np.asarray(m.faces), process=False)
        self.cloth = scene.gs.add_entity(
            gs.morphs.Mesh(file=G.cached_obj(mesh, "tshirt"), pos=(0.0, 0.0, 0.0)),
            material=self.material(),
            surface=gs.surfaces.Rough(color=self.color, double_sided=True),
        )
        scene.handles.entities["cloth"] = self.cloth
        scene.handles.positions["cloth"] = lambda: to_np(self.cloth.get_verts_pos()).reshape(-1, 3)
        self.rest_xy = xy
        self.folds = self._plan(xy)
        self.goal = self._goal_points(xy, top + 0.002, v[:, 2] > 0.5 * v[:, 2].max())
        self.on_table_z = top + 0.1
        hull = ConvexHull(self.goal[:, :2])
        loop = self.goal[hull.vertices, :2]
        scene.add_visual_mesh("goal", G.strip_mesh(np.concatenate([loop, loop[:1]]), top, 0.005, 0.0012), GOAL_COLOR)

    def _local(self, xy):
        return (np.asarray(xy) - self.center) @ self.Rz

    def _world(self, p):
        return np.asarray(p, float) @ self.Rz.T + self.center

    def _plan(self, xy):
        """Per side, the sleeve fold and that side's hem corner fold. Two hands do the sleeves together and then the
        two hem corners together, which lays the bottom half over both sleeves."""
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
        held: set[int] = set()
        for arm in scene.arms:
            arm.grasp_handler = ShirtGrasp(self.cloth, lambda: scene.positions("cloth"), held)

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
                       "on_table": bool(p[:, 2].max() < self.on_table_z)},
                      {"vertex_error": e, "region_errors": r, "slide": float(np.linalg.norm(self._vertex_errors(scene)[1])),
                       "chamfer_to_goal": d,
                       "goal_reward": goal_reward(d), "footprint_xy": np.ptp(p[:, :2], 0).round(3).tolist()})
