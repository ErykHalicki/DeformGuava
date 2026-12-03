"""Pour-Water with a mug: the robot picks a full mug up by its handle, pours the water into a bowl and puts it back.

The mug is one free rigid body: the leak-tight non-convex cup mesh of the Pour-Water task (fine SDF) plus a D-shaped
handle of box segments, drawn as a swept tube. The handle's straight top bar is what a top-down pinch grasps, with
the jaws closing across the handle plane.
"""
from __future__ import annotations

import hashlib

import numpy as np
import trimesh

import genesis as gs

from .. import franka as F
from .. import geometry as G
from ..camera import look_at
from ..scene import GenesisScene, to_np
from .base import InitialRobot, result
from .pour import BOWL_FLOOR, BOWL_H, BOWL_R, BOWL_WALL, CUP_FLOOR, CUP_H, CUP_R, CUP_SDF_CELL, CUP_WALL, LIQUID_E, \
    PARTICLE, PourWater

HANDLE_T = 0.016
HANDLE_W = 0.014
HANDLE_PATCH = 0.007
GRIP_FORCE = 50.0
FINGER_FORCE_MAX = 70.0
HANDLE_TOP_Z = 0.060
HANDLE_BOT_Z = 0.020
HANDLE_REACH = 0.048
HANDLE_CORNER = 0.016
HANDLE_ROOT = CUP_R - 0.006
GRASP_U = CUP_R + 0.019
MUG_RHO = 500.0
MUG_YAW = -np.pi / 2


def handle_path(n_arc: int = 6) -> np.ndarray:
    """Handle centreline in the mug's x-z plane (x outward from the cup axis), from the top root to the bottom root."""
    uc, rc = CUP_R + HANDLE_REACH, HANDLE_CORNER
    a = np.linspace(0.5 * np.pi, 0.0, n_arc + 1)
    top = [(uc - rc + rc * np.cos(t), HANDLE_TOP_Z - rc + rc * np.sin(t)) for t in a]
    bot = [(uc - rc + rc * np.cos(t), HANDLE_BOT_Z + rc + rc * np.sin(t)) for t in -a[::-1]]
    return np.array([(HANDLE_ROOT, HANDLE_TOP_Z)] + top + bot + [(HANDLE_ROOT, HANDLE_BOT_Z)])


def handle_boxes():
    """(centre, length, angle in the x-z plane) of the collision box on each segment of the handle path."""
    p = handle_path()
    out = []
    for a, b in zip(p[:-1], p[1:]):
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-9:
            continue
        out.append((0.5 * (a + b), ln + (0.0 if ln > 0.02 else 0.6 * HANDLE_T), float(np.arctan2(d[1], d[0]))))
    return out


def handle_mesh() -> trimesh.Trimesh:
    """Swept square tube along the handle path with mitred joints (visual)."""
    p = handle_path()
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    h = 0.5 * HANDLE_T
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    verts = []
    for q, n in zip(p, nrm):
        for sy, sn in corners:
            xz = q + sn * h * n
            verts.append((xz[0], sy * 0.5 * HANDLE_W, xz[1]))
    verts = np.array(verts)
    faces = []
    m = len(p)
    for i in range(m - 1):
        for k in range(4):
            a, b = 4 * i + k, 4 * i + (k + 1) % 4
            c, d = a + 4, b + 4
            faces += [(a, b, d), (a, d, c)]
    faces += [(0, 2, 1), (0, 3, 2), (4 * (m - 1), 4 * (m - 1) + 1, 4 * (m - 1) + 2),
              (4 * (m - 1), 4 * (m - 1) + 2, 4 * (m - 1) + 3)]
    mesh = trimesh.Trimesh(verts, np.array(faces), process=False)
    mesh.fix_normals()
    return mesh


def _box_mesh(c, ln, ang):
    box = trimesh.creation.box((ln, HANDLE_W, HANDLE_T))
    T = np.eye(4)
    T[:3, :3] = trimesh.transformations.rotation_matrix(-ang, (0, 1, 0))[:3, :3]
    T[:3, 3] = (c[0], 0.0, c[1])
    box.apply_transform(T)
    return box


def mug_mjcf() -> str:
    """MJCF of the mug: cup mesh (non-convex collision), handle boxes (collision only), handle tube (visual only),
    with the mass and inertia of the solid at MUG_RHO."""
    cup = G.cup_mesh(CUP_R, CUP_H, CUP_WALL, CUP_FLOOR)
    cup_path = G.cached_obj(cup, "mug_cup")
    vis_path = G.cached_obj(handle_mesh(), "mug_handle")
    boxes = handle_boxes()
    parts = [cup] + [_box_mesh(c, ln, a) for c, ln, a in boxes]
    mass, com, inertia = 0.0, np.zeros(3), np.zeros((3, 3))
    props = []
    for m in parts:
        mm = MUG_RHO * m.volume
        props.append((mm, m.center_mass, m.moment_inertia * MUG_RHO))
        mass += mm
        com += mm * m.center_mass
    com /= mass
    for mm, c, I in props:
        d = c - com
        inertia += I + mm * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    I = inertia
    geoms = [f'<geom name="cup" type="mesh" mesh="mug_cup" density="0"/>']
    for k, (c, ln, a) in enumerate(boxes):
        geoms.append(f'<geom name="handle{k}" type="box" size="{0.5 * ln} {0.5 * HANDLE_W} {0.5 * HANDLE_T}" '
                     f'pos="{c[0]} 0 {c[1]}" euler="0 {-a} 0" group="3" density="0"/>')
    geoms.append('<geom type="mesh" mesh="mug_handle_vis" contype="0" conaffinity="0" density="0"/>')
    xml = (f'<mujoco model="mug"><compiler angle="radian"/><asset><mesh name="mug_cup" file="{cup_path}"/>'
           f'<mesh name="mug_handle_vis" file="{vis_path}"/></asset><worldbody><body name="mug"><freejoint/>'
           f'<inertial pos="{com[0]} {com[1]} {com[2]}" mass="{mass}" '
           f'fullinertia="{I[0, 0]} {I[1, 1]} {I[2, 2]} {I[0, 1]} {I[0, 2]} {I[1, 2]}"/>'
           f'{"".join(geoms)}</body></worldbody></mujoco>')
    G.MESH_CACHE.mkdir(parents=True, exist_ok=True)
    path = G.MESH_CACHE / f"mug_{hashlib.sha1(xml.encode()).hexdigest()[:16]}.xml"
    if not path.exists():
        path.write_text(xml)
    return str(path)


class PourMug(PourWater):
    name = "genesis_pour_mug"
    daxbench_name = "Pour-Water (mug)"
    instruction = "Pick up the mug by its handle and pour the water into the bowl."
    fill = 0.55
    success_fraction = 0.7
    max_spill = 0.1
    video_camera = look_at((0.50, 0.04, 1.06), (-0.03, 0.0, 0.91), 48)

    def sim_settings(self):
        s = super().sim_settings()
        s.grip_force = GRIP_FORCE
        s.rigid = {"enable_torsional_friction": True, "noslip_iterations": 10}
        return s

    def object_names(self):
        return {"mug": "mug", "mug handle": "mug handle", "bowl": "bowl", "water": "water"}

    def _layout(self, rng):
        mug_xy = np.array([-0.06, -0.10]) + rng.uniform([-0.03, -0.02], [0.03, 0.02])
        bowl_xy = np.array([0.02, 0.12]) + rng.uniform([-0.03, -0.02], [0.03, 0.02])
        return mug_xy, bowl_xy

    def build(self, scene: GenesisScene, rng):
        self.mug_xy, self.bowl_xy = self._layout(rng)
        self._add_container(scene, "bowl", G.container_mjcf("bowl", BOWL_R, BOWL_H, BOWL_WALL, BOWL_FLOOR, free=False),
                            (self.bowl_xy[0], self.bowl_xy[1], F.TABLE_TOP_Z), (0.92, 0.92, 0.88))
        quat = (np.cos(0.5 * MUG_YAW), 0.0, 0.0, np.sin(0.5 * MUG_YAW))
        self.mug = scene.gs.add_entity(
            gs.morphs.MJCF(file=mug_mjcf(), pos=(self.mug_xy[0], self.mug_xy[1], F.TABLE_TOP_Z), quat=quat,
                           convexify=False, watertighten=None, align=False),
            material=gs.materials.Rigid(needs_coup=True, coup_friction=0.4, friction=0.6,
                                        friction_torsional=HANDLE_PATCH, sdf_cell_size=CUP_SDF_CELL, sdf_max_res=256),
            surface=gs.surfaces.Default(color=(0.20, 0.42, 0.62)),
        )
        scene.handles.entities["mug"] = self.mug
        scene.handles.positions["mug"] = lambda: self.mug_pose(scene)[:3, 3].copy()
        scene.handles.positions["mug handle"] = lambda: self.grasp_point(scene)
        r_in = CUP_R - CUP_WALL - 0.5 * PARTICLE
        z0 = F.TABLE_TOP_Z + CUP_FLOOR + 0.5 * PARTICLE
        h = self.fill * (CUP_H - CUP_FLOOR)
        self.liquid = scene.gs.add_entity(
            gs.morphs.Cylinder(pos=(self.mug_xy[0], self.mug_xy[1], z0 + 0.5 * h), radius=r_in, height=h),
            material=gs.materials.MPM.Liquid(E=LIQUID_E, nu=0.2, rho=1000.0, sampler="regular"),
            surface=self.surface(),
        )
        scene.handles.entities[self.liquid_name] = self.liquid
        scene.handles.positions[self.liquid_name] = lambda: to_np(self.liquid.get_particles_pos()).reshape(-1, 3)

    def initial_robot(self, scene: GenesisScene, rng):
        return InitialRobot(F.HOME_JOINTS.copy(), F.FINGER_MAX)

    def after_reset(self, scene: GenesisScene):
        f = np.full(2, FINGER_FORCE_MAX)
        scene.franka.set_dofs_force_range(-f, f, scene.fingers)

    def mug_pose(self, scene) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = F.wxyz_to_mat(to_np(self.mug.get_quat()).reshape(-1))
        T[:3, 3] = to_np(self.mug.get_pos()).reshape(-1)
        return T

    def grasp_point(self, scene) -> np.ndarray:
        T = self.mug_pose(scene)
        return T[:3, :3] @ np.array([GRASP_U, 0.0, HANDLE_TOP_Z]) + T[:3, 3]

    def in_mug(self, scene, p=None):
        p = scene.positions(self.liquid_name) if p is None else p
        T = self.mug_pose(scene)
        q = (p - T[:3, 3]) @ T[:3, :3]
        r = np.linalg.norm(q[:, :2], axis=1)
        return (r < CUP_R - CUP_WALL + 0.004) & (q[:, 2] > CUP_FLOOR - 0.006) & (q[:, 2] < CUP_H + 0.004)

    def score(self, scene):
        p = scene.positions(self.liquid_name)
        in_bowl = self._in_bowl(p)
        in_mug = self.in_mug(scene, p)
        frac = float(in_bowl.mean())
        spill = float((~in_bowl & ~in_mug).mean())
        T = self.mug_pose(scene)
        upright = float(T[2, 2])
        on_table = abs(T[2, 3] - F.TABLE_TOP_Z) < 0.01 and np.all(np.abs(T[:2, 3]) < np.array(F.TABLE_HALF[:2]) - 0.05)
        checks = {"liquid_in_bowl": frac >= self.success_fraction, "little_spill": spill <= self.max_spill,
                  "mug_upright_on_table": bool(upright > np.cos(np.deg2rad(15)) and on_table)}
        return result(checks, {"liquid_fraction_in_bowl": frac, "liquid_fraction_in_mug": float(in_mug.mean()),
                               "liquid_fraction_spilled": spill, "mug_tilt_deg": float(np.rad2deg(np.arccos(
                                   np.clip(upright, -1, 1)))), "daxbench_reward": self.reward(scene)})
