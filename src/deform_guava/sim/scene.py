"""Genesis scene: PD-controlled Franka Panda + table + deformables (DLO-Lab rods, PBD cloth or SPH liquid).

The arm tracks joint targets under a joint speed limit with stiff PD control, so it pushes on and is pushed by
the deformables through Genesis's couplers. The fingers close under force control (so a rope is held by
friction) and open under position control. Tasks add their objects before ``build`` and can register a grasp
handler (cloth pinning) that runs after every control step.
"""
from __future__ import annotations

import os

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import trimesh

import genesis as gs
from genesis.engine.solvers.rod_solver import RodEntity

from . import franka as F
from . import geometry as G
from .camera import CameraPose

_PRECISION: str | None = None


def ensure_init(precision: str) -> None:
    global _PRECISION
    if _PRECISION is None:
        backend = gs.cpu if os.environ.get("GENESIS_BACKEND") == "cpu" else gs.gpu
        gs.init(backend=backend, precision=precision, logging_level="warning", seed=0)
        _PRECISION = precision
    elif _PRECISION != precision:
        raise RuntimeError(f"Genesis already initialised with precision {_PRECISION}, task needs {precision}.")


def to_np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


@dataclass
class SimSettings:
    substep_dt: float = 2e-4
    precision: str = "32"
    sph_particle_size: float = 0.01
    pbd_particle_size: float = 0.01
    mpm_grid_density: float = 64.0
    mpm_thin_walls: bool = False
    particle_lower: tuple[float, float, float] = (-0.5, -0.5, 0.0)
    particle_upper: tuple[float, float, float] = (0.5, 0.5, 1.6)
    rod_damping: float = 10.0
    rod_angular_damping: float = 5.0
    robot_coupled: bool = True
    robot_coup_links: tuple[str, ...] | None = None
    robot_coup_type: str | None = None
    robot_urdf: str = "urdf/panda_bullet/panda.urdf"
    ipc: dict | None = None
    robot_friction: float = 0.9
    table_friction: float = 0.6
    grip_force: float = 20.0
    grip_position: float | None = None
    rope_grasp: str = "friction"
    rigid: dict | None = None


@dataclass
class Handles:
    entities: dict = field(default_factory=dict)
    positions: dict[str, Callable[[], np.ndarray]] = field(default_factory=dict)


class RopePinGrasp:
    """Pinned rope grasp (``SimSettings.rope_grasp = "pin"``), as DLO-Lab attaches a rope vertex kinematically: when
    the fingers stop closing, the rod vertices lying between the finger pads are welded to the hand at their current
    offset; none there, nothing is attached. Opening the fingers detaches them."""

    PAD_HALF_WIDTH = 0.012
    PAD_LENGTH = 0.035
    GAP_MARGIN = 0.004

    def __init__(self):
        self.pinned: list[tuple[object, np.ndarray]] = []
        self.tried = False

    def __call__(self, scene, closing):
        if scene.finger_mode != "force":
            if self.pinned:
                for ent, ids in self.pinned:
                    ent.detach(ids)
                self.pinned = []
            self.tried = False
            return
        if self.tried:
            return
        self.tried = True
        T = scene.link_pose(scene.hand)
        half_gap = float(np.max(scene.measured_q()[7:9])) + self.GAP_MARGIN
        for name, ent in scene.handles.entities.items():
            if not isinstance(getattr(ent, "_real", ent), RodEntity):
                continue
            loc = (scene.positions(name) - T[:3, 3]) @ T[:3, :3]
            inside = ((np.abs(loc[:, 0]) <= self.PAD_HALF_WIDTH) & (np.abs(loc[:, 1]) <= half_gap)
                      & (loc[:, 2] >= F.HAND_TO_TCP - self.PAD_LENGTH) & (loc[:, 2] <= F.HAND_TO_TCP + 0.01))
            ids = np.nonzero(inside)[0]
            if len(ids):
                ent.attach_to_link(scene.hand, ids)
                self.pinned.append((ent, ids))


class GenesisScene:
    CONTROL_DT = 0.05
    JOINT_SPEED = 1.6
    FINGER_SPEED = 0.08
    CLOSE_SPEED = 0.05
    CONTACT_LAG = 0.0015
    STALL_SPEED = 0.01
    KP = np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 200, 200], dtype=float)
    KV = np.array([450, 450, 350, 350, 200, 200, 200, 20, 20], dtype=float)
    FORCE = np.array([87, 87, 87, 87, 12, 12, 12, 30, 30], dtype=float)

    def __init__(self, settings: SimSettings, cameras: dict[str, CameraPose], cam_size=(640, 480), render=True,
                 video_size: int | None = None):
        ensure_init(settings.precision)
        s = self.settings = settings
        self.cam_poses = dict(cameras) if render else {}
        self.cam_size = cam_size
        self.video_size = video_size
        self.handles = Handles()
        self.grasp_handler = None
        self.gs = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.CONTROL_DT, substeps=int(round(self.CONTROL_DT / s.substep_dt))),
            sph_options=gs.options.SPHOptions(particle_size=s.sph_particle_size, lower_bound=s.particle_lower,
                                              upper_bound=s.particle_upper),
            mpm_options=gs.options.MPMOptions(grid_density=s.mpm_grid_density, lower_bound=s.particle_lower,
                                              upper_bound=s.particle_upper, enable_CPIC=s.mpm_thin_walls),
            pbd_options=gs.options.PBDOptions(particle_size=s.pbd_particle_size, lower_bound=s.particle_lower,
                                              upper_bound=s.particle_upper),
            vis_options=gs.options.VisOptions(show_world_frame=False, background_color=(0.86, 0.88, 0.92),
                                              ambient_light=(0.25, 0.25, 0.25), shadow=True,
                                              plane_reflection=False),
            renderer=gs.renderers.Rasterizer(),
            show_viewer=False,
            **({} if s.ipc is None else {"coupler_options": gs.options.IPCCouplerOptions(**s.ipc)}),
            **({} if s.rigid is None else {"rigid_options": gs.options.RigidOptions(**s.rigid)}),
        )
        self.gs.sim.rod_solver.options.damping = s.rod_damping
        self.gs.sim.rod_solver.options.angular_damping = s.rod_angular_damping
        self._add_room()
        self._add_robot()

    def _add_room(self):
        self.gs.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(needs_coup=False),
                           surface=gs.surfaces.Default(color=(0.78, 0.78, 0.8)))
        hx, hy, hz = F.TABLE_HALF
        self.table = self.gs.add_entity(
            gs.morphs.Box(pos=(0.0, 0.0, F.TABLE_TOP_Z - hz), size=(2 * hx, 2 * hy, 2 * hz), fixed=True),
            material=gs.materials.Rigid(needs_coup=True, coup_friction=self.settings.table_friction),
            surface=gs.surfaces.Default(color=(0.62, 0.48, 0.34)),
        )
        leg_h = F.TABLE_TOP_Z - 2 * hz
        legs = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                leg = trimesh.creation.box((0.05, 0.05, leg_h))
                leg.apply_translation((sx * (hx - 0.04), sy * (hy - 0.04), 0.5 * leg_h))
                legs.append(leg)
        self.add_visual_mesh("table_legs", trimesh.util.concatenate(legs), (0.45, 0.34, 0.24))
        pedestal = trimesh.creation.cylinder(radius=0.09, height=F.BASE_POS[2])
        pedestal.apply_translation((F.BASE_POS[0], 0.0, 0.5 * F.BASE_POS[2]))
        self.add_visual_mesh("pedestal", pedestal, (0.2, 0.2, 0.22))

    def _add_robot(self):
        s = self.settings
        self.franka = self.gs.add_entity(
            gs.morphs.URDF(file=s.robot_urdf, pos=tuple(F.BASE_POS), fixed=True,
                           links_to_keep=["panda_grasptarget", "panda_hand"]),
            material=gs.materials.Rigid(needs_coup=s.robot_coupled, coup_friction=s.robot_friction,
                                        coup_links=s.robot_coup_links, coup_type=s.robot_coup_type),
            surface=gs.surfaces.Smooth(),
        )

    def add_visual_mesh(self, name: str, mesh: trimesh.Trimesh, color, pos=(0.0, 0.0, 0.0)):
        ent = self.gs.add_entity(
            gs.morphs.Mesh(file=G.cached_obj(mesh, name), pos=tuple(pos), fixed=True, collision=False,
                           convexify=False),
            material=gs.materials.Rigid(needs_coup=False),
            surface=gs.surfaces.Default(color=tuple(color)),
        )
        self.handles.entities[name] = ent
        return ent

    def add_rigid_mesh(self, name: str, mesh: trimesh.Trimesh, color, pos, quat=(1.0, 0.0, 0.0, 0.0), fixed=True,
                       friction=0.4, rho=500.0, coupled=True, **morph_kw):
        ent = self.gs.add_entity(
            gs.morphs.Mesh(file=G.cached_obj(mesh, name), pos=tuple(pos), quat=tuple(quat), fixed=fixed, **morph_kw),
            material=gs.materials.Rigid(rho=rho, needs_coup=coupled, coup_friction=friction, friction=friction),
            surface=gs.surfaces.Default(color=tuple(color)),
        )
        self.handles.entities[name] = ent
        return ent

    def build(self):
        sizes = {name: tuple(self.cam_size) for name in self.cam_poses}
        if self.video_size is not None:
            sizes.update({f"{name}/video": (self.video_size, self.video_size) for name in self.cam_poses})
        self.cameras = {}
        for key, res in sizes.items():
            p = self.cam_poses[key.split("/")[0]]
            self.cameras[key] = self.gs.add_camera(res=res, pos=tuple(p.pos), lookat=tuple(p.lookat()), up=tuple(p.up()),
                                                   fov=p.fovy, GUI=False)
        self.gs.build()
        self.motors = np.arange(7)
        self.fingers = np.arange(7, 9)
        self.franka.set_dofs_kp(self.KP)
        self.franka.set_dofs_kv(self.KV)
        self.franka.set_dofs_force_range(-self.FORCE, self.FORCE)
        self.hand = self.franka.get_link("panda_hand")
        self.tcp_link = self.franka.get_link("panda_grasptarget")
        self.left_finger = self.franka.get_link("panda_leftfinger")
        self.right_finger = self.franka.get_link("panda_rightfinger")
        self.q = np.zeros(9)
        self.sim_time = 0.0
        self.finger_mode = "position"
        self.finger_closing = False
        self.finger_v = 0.0
        self.finger_hold: float | None = None
        return self

    def reset_robot(self, q7: np.ndarray, finger: float = F.FINGER_MAX):
        self.q[:7] = q7
        self.q[7:] = finger
        self.franka.set_qpos(self.q.copy())
        self.franka.control_dofs_position(self.q.copy())
        self.finger_mode, self.finger_closing, self.finger_v = "position", False, 0.0
        if self.settings.rope_grasp == "pin":
            self.grasp_handler = RopePinGrasp()

    def measured_q(self) -> np.ndarray:
        return to_np(self.franka.get_dofs_position()).reshape(-1)

    def finger_opening(self) -> float:
        return float(self.measured_q()[7:].mean())

    def finger_speed(self) -> float:
        return float(to_np(self.franka.get_dofs_velocity(self.fingers)).reshape(-1).mean())

    def tcp_world(self, q: np.ndarray | None = None) -> np.ndarray:
        T = F.tcp_pose_base(self.q if q is None else q)
        T[:3, 3] += F.BASE_POS
        return T

    def link_pose(self, link) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = F.wxyz_to_mat(to_np(link.get_quat()).reshape(-1))
        T[:3, 3] = to_np(link.get_pos()).reshape(-1)
        return T

    def control_step(self, q_target: np.ndarray, finger_target: float):
        """Advance one 20 Hz control step (a single Genesis step) toward a 7-joint target and per-finger opening [m]."""
        dt = self.CONTROL_DT
        q_target = np.clip(np.asarray(q_target[:7], dtype=np.float64), F.JOINT_LOWER, F.JOINT_UPPER)
        finger_target = float(np.clip(finger_target, 0.0, F.FINGER_MAX))
        self.q[:7] += np.clip(q_target - self.q[:7], -self.JOINT_SPEED * dt, self.JOINT_SPEED * dt)
        self.franka.control_dofs_position(self.q[:7], self.motors)
        closing = self._fingers(finger_target, dt)
        if hasattr(self.grasp_handler, "before_step"):
            self.grasp_handler.before_step(self, closing)
        self.gs.step()
        self.sim_time += dt
        if self.grasp_handler is not None:
            self.grasp_handler(self, closing)

    def _fingers(self, target: float, dt: float) -> bool:
        if self.finger_hold is not None:
            self.q[7:] = self.finger_hold
            self.franka.control_dofs_position(self.q[7:], self.fingers)
            return False
        if self.finger_mode == "force":
            if target <= self.q[7] + 1e-4:
                self.q[7:] = max(target, 0.0)
                return True
            self.finger_mode = "position"
            self.q[7:] = self.finger_opening()
        if target < self.q[7] - 1e-4 or (self.finger_closing and target <= self.q[7] + 1e-4):
            blocked = self.finger_opening() - self.q[7] > self.CONTACT_LAG and -self.finger_speed() < self.STALL_SPEED
            step = min(self.q[7] - max(target, 0.0), self.CLOSE_SPEED * dt)
            self.q[7:] -= step
            self.finger_v, self.finger_closing = step / dt, True
            if blocked or self.q[7] <= 1e-3:
                self.finger_mode, self.finger_closing, self.finger_v = "force", False, 0.0
                if self.settings.grip_position is None:
                    self.franka.control_dofs_force(np.full(2, -self.settings.grip_force), self.fingers)
                else:
                    self.franka.control_dofs_position(np.full(2, self.settings.grip_position), self.fingers)
            else:
                self.franka.control_dofs_position(self.q[7:], self.fingers)
            return True
        self.finger_closing, self.finger_v = False, 0.0
        self.q[7:] += np.clip(target - self.q[7], -self.FINGER_SPEED * dt, self.FINGER_SPEED * dt)
        self.franka.control_dofs_position(self.q[7:], self.fingers)
        return False

    def positions(self, name: str) -> np.ndarray:
        return self.handles.positions[name]()

    def render(self, name: str, depth: bool = False):
        out = self.cameras[name].render(rgb=True, depth=depth)
        rgb = to_np(out[0])
        if not depth:
            return rgb
        return rgb, to_np(out[1]).astype(np.float32)
