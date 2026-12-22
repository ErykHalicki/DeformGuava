"""Genesis scene: the rig's PD-controlled arms + table + deformables (DLO-Lab rods, IPC cloth or MPM liquid).

The rig (``rig.py``) is a single Franka Panda or two YAM arms. Each arm tracks joint targets under a joint speed
limit with stiff PD control, so it pushes on and is pushed by the deformables through Genesis's couplers. The fingers
close under force control (so a rope is held by friction) and open under position control. Tasks add their objects
before ``build`` and can register a grasp handler per arm (cloth pinning) that runs after every control step.
``scene.arms`` holds the arms, in the rig's order.
"""
from __future__ import annotations

import os

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import trimesh

import genesis as gs
from genesis.engine.solvers.rod_solver import RodEntity

from . import backdrop as B
from . import geometry as G
from . import nyx as N
from . import wood as W
from .camera import CameraPose, MountedCamera, camera_sizes, genesis_camera
from .kinematics import MAX_JUMP, rotation_error, transform, wxyz_to_mat
from .rig import ArmSpec, Rig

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
    """Once the closing fingers stop, each squeezes with ``grip_force``: as a set force, or with ``grip_spring`` as
    its PD pulled ``grip_force / kp`` past where it stopped, so the squeeze is damped and the same on any arm.
    ``grip_position`` instead holds the fingers at that opening."""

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
    robot_coup_links: tuple[str, ...] | str | None = None
    robot_coup_type: str | None = None
    robot_urdf: str | None = None
    ipc: dict | None = None
    robot_friction: float = 0.9
    table_friction: float = 0.6
    grip_force: float = 20.0
    grip_spring: bool = False
    grip_position: float | None = None
    rigid: dict | None = None


@dataclass
class Handles:
    entities: dict = field(default_factory=dict)
    positions: dict[str, Callable[[], np.ndarray]] = field(default_factory=dict)


class RopePinGrasp:
    """Every arm in a scene with rope grasps it pinned, as DLO-Lab attaches a rope vertex kinematically: when the
    fingers stop closing, the rod vertices lying between the finger pads are welded to the hand at their current
    offset. Fingers that stopped before both pads reached the rope (on the table, say) hold nothing. Opening the
    fingers detaches them."""

    PAD_HALF_WIDTH = 0.012
    PAD_LENGTH = 0.035
    GAP_MARGIN = 0.004

    def __init__(self):
        self.pinned: list[tuple[object, np.ndarray]] = []
        self.tried = False

    def __call__(self, arm, closing):
        if arm.finger_mode != "force":
            if self.pinned:
                for ent, ids in self.pinned:
                    ent.detach(ids)
                self.pinned = []
            self.tried = False
            return
        if self.tried:
            return
        self.tried = True
        scene = arm.scene
        T = arm.tcp_pose()
        fingers = arm.measured_q()[arm.fingers]
        half_gap = float(np.max(fingers)) + self.GAP_MARGIN
        held, lo, hi = [], np.inf, -np.inf
        for name, ent in scene.handles.entities.items():
            if not isinstance(getattr(ent, "_real", ent), RodEntity):
                continue
            loc = (scene.positions(name) - T[:3, 3]) @ T[:3, :3]
            inside = ((np.abs(loc[:, 0]) <= self.PAD_HALF_WIDTH) & (np.abs(loc[:, 1]) <= half_gap)
                      & (loc[:, 2] >= -self.PAD_LENGTH) & (loc[:, 2] <= 0.01))
            ids = np.nonzero(inside)[0]
            if len(ids):
                r = ent.material.segment_radius
                held.append((ent, ids))
                lo, hi = min(lo, loc[ids, 1].min() - r), max(hi, loc[ids, 1].max() + r)
        if float(np.sum(fingers)) <= hi - lo + self.GAP_MARGIN:
            for ent, ids in held:
                ent.attach_to_link(arm.hand, ids)
            self.pinned = held


REACH_TOL = (0.03, np.radians(10.0))


class Arm:
    """One arm of the rig: its entity, the joint targets it tracks, the finger state machine and its link handles.

    ``q`` is the commanded joints followed by the two finger openings. ``grasp_handler(arm, closing)`` runs after
    every control step and its optional ``before_step(arm, closing)`` before it, so a task pins what this gripper
    holds. Poses are world poses; ``ik`` takes a world target.
    """

    def __init__(self, scene: "GenesisScene", spec: ArmSpec):
        self.scene, self.spec, self.model, self.name = scene, spec, spec.model, spec.name
        self.n = n = self.model.n
        self.motors, self.fingers = np.arange(n), np.arange(n, n + 2)
        self.base = spec.base()
        self.q = np.zeros(n + 2)
        self.entity = self.hand = self.tcp_link = self.left_finger = self.right_finger = None
        self.grasp_handler = None
        self.finger_mode, self.finger_closing, self.finger_v = "position", False, 0.0
        self.finger_hold: float | None = None
        self._yaw_windows: dict[tuple, tuple[float, float]] = {}

    def bind(self, entity):
        m = self.model
        self.entity = entity
        entity.set_dofs_kp(m.kp)
        entity.set_dofs_kv(m.kv)
        entity.set_dofs_force_range(-m.force, m.force)
        self.finger_kp = float(m.kp[-1])
        if self.scene.settings.ipc is not None and m.ipc_finger_gains is not None:
            kp, kv, force = m.ipc_finger_gains
            self.finger_kp = kp
            entity.set_dofs_kp(np.full(2, kp), self.fingers)
            entity.set_dofs_kv(np.full(2, kv), self.fingers)
            entity.set_dofs_force_range(np.full(2, -force), np.full(2, force), self.fingers)
        self.hand = entity.get_link(m.hand_link)
        self.tcp_link = entity.get_link(m.tcp_link) if m.tcp_link else None
        self.left_finger, self.right_finger = (entity.get_link(name) for name in m.finger_links)

    def link(self, name: str):
        return self.entity.get_link(name)

    def reset(self, q: np.ndarray, finger: float | None = None):
        self.q[:self.n] = q
        self.q[self.n:] = self.model.finger_max if finger is None else finger
        self.entity.set_qpos(self.q.copy())
        self.entity.control_dofs_position(self.q.copy())
        self.finger_mode, self.finger_closing, self.finger_v = "position", False, 0.0
        if any(isinstance(getattr(e, "_real", e), RodEntity) for e in self.scene.handles.entities.values()):
            self.grasp_handler = RopePinGrasp()

    def measured_q(self) -> np.ndarray:
        return to_np(self.entity.get_dofs_position()).reshape(-1)

    def finger_opening(self) -> float:
        return float(self.measured_q()[self.n:].mean())

    def finger_speed(self) -> float:
        return float(to_np(self.entity.get_dofs_velocity(self.fingers)).reshape(-1).mean())

    def tcp_world(self, q: np.ndarray | None = None) -> np.ndarray:
        """Grasp point pose from the joints (the commanded ones by default)."""
        return self.base @ self.model.tcp_pose(self.q if q is None else q)

    def eef_world(self, q: np.ndarray | None = None) -> np.ndarray:
        return self.base @ self.model.eef_pose(self.q if q is None else q)

    def tcp_pose(self) -> np.ndarray:
        """Grasp point pose from the simulated hand link."""
        return self.scene.link_pose(self.hand) @ self.model.hand_to_tcp

    def ik(self, pos_world, R_world, q0: np.ndarray | None = None, **kw) -> np.ndarray:
        """Joints putting the end-effector at a world pose, from ``q0`` (the commanded joints by default)."""
        Rb = self.base[:3, :3]
        pos = Rb.T @ (np.asarray(pos_world, dtype=np.float64) - self.base[:3, 3])
        return self.model.ik(pos, Rb.T @ np.asarray(R_world, dtype=np.float64), self.q if q0 is None else q0, **kw)

    def reach(self, pos_world, R_world, q0: np.ndarray) -> tuple[np.ndarray, bool]:
        """Tracking IK from ``q0`` (no restarts, so the joints stay on q0's branch): the joints and whether they reach
        the world pose within ``REACH_TOL`` (m, rad) with no joint moving more than ``kinematics.MAX_JUMP`` from q0, so a
        solution on another branch of the arm counts as out of reach."""
        Rb = self.base[:3, :3]
        pos = Rb.T @ (np.asarray(pos_world, dtype=np.float64) - self.base[:3, 3])
        q, dp, dr = self.model.chain.closest(pos, Rb.T @ np.asarray(R_world, dtype=np.float64), q0[:self.n], 60,
                                             restarts=0)
        return q, dp <= REACH_TOL[0] and dr <= REACH_TOL[1] and float(np.max(np.abs(q - q0[:self.n]))) <= MAX_JUMP

    def yaw_window(self, pos_world, margin: float = 0.15, step: float = 0.05) -> tuple[float, float]:
        """The grasp yaws (``down_rotation(yaw)``) the arm reaches at ``pos_world``, as one interval (lo, hi) that
        turns continuously through them, ``margin`` inside its ends: the joint limits (the wrist's most of all) bound
        it. Found from the URDF kinematics alone by sweeping the yaw with ``reach`` both ways from the reachable one
        nearest the home pose's, seeded from the home joints, so it depends on the position only; cached on a 2 cm
        grid. A position out of reach takes the window of the nearest reachable one on the way to the middle of the
        arm's ``reach`` in its direction, between 2 and 20 cm above the table."""
        cell = np.round(np.asarray(pos_world, dtype=np.float64) / 0.02) * 0.02
        lo, hi = self.spec.reach
        out = cell[:2] - self.base[:2, 3]
        dist = float(np.linalg.norm(out))
        anchor = self.base[:2, 3] + (out / dist if dist > 1e-9 else np.array([1.0, 0.0])) * 0.5 * (lo + min(hi, 1.0))
        top = self.scene.rig.table_top_z
        toward = np.array([*anchor, np.clip(cell[2], top + 0.02, top + 0.20)]) - cell
        span = float(np.linalg.norm(toward))
        for d in np.append(np.arange(0.0, span, 0.02), span):
            key = tuple(np.round((cell + d * toward / max(span, 1e-9)) / 0.02).astype(int))
            if key not in self._yaw_windows:
                self._yaw_windows[key] = self._sweep_yaw(np.array(key) * 0.02, step)
            if self._yaw_windows[key] is not None:
                lo, hi = self._yaw_windows[key]
                if hi - lo >= 2 * np.pi:
                    return lo, hi
                return lo + margin, max(hi - margin, lo + margin)
        raise ValueError(f"{self.name} reaches no top-down grasp between {np.round(pos_world, 3)} and mid-reach")

    def lift_height(self, xy, min_span: float = 0.6, step: float = 0.05) -> float:
        """How high [m] above the table top the arm holds a top-down grasp over ``xy`` with at least ``min_span`` rad
        of grasp yaw to turn through, to 2 cm (0 when it reaches none there)."""
        top = self.scene.rig.table_top_z

        def ok(cell):
            key = tuple(np.round(np.array([xy[0], xy[1], top + 0.02 * cell]) / 0.02).astype(int))
            if key not in self._yaw_windows:
                self._yaw_windows[key] = self._sweep_yaw(np.array(key) * 0.02, step)
            w = self._yaw_windows[key]
            return w is not None and w[1] - w[0] >= min_span

        lo, hi = 1, 40
        if not ok(lo):
            return 0.0
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        return 0.02 * lo

    def _sweep_yaw(self, pos, step):
        home = self.spec.home_joints()
        R = self.eef_world(home)[:3, :3]
        yaws = np.arange(-np.pi, np.pi, step)
        err = [np.linalg.norm(rotation_error(R, self.down_rotation(y))) for y in yaws]
        Rb = self.base[:3, :3]
        local = Rb.T @ (pos - self.base[:3, 3])
        for y0 in yaws[np.argsort(err)][:8]:
            q, dp, dr = self.model.chain.closest(local, Rb.T @ self.down_rotation(y0), home)
            if dp <= REACH_TOL[0] and dr <= REACH_TOL[1]:
                break
        else:
            return None
        ends = []
        for sign in (1.0, -1.0):
            qk, y = q, y0
            while abs(y - y0) < 2 * np.pi:
                qn, ok = self.reach(pos, self.down_rotation(y + sign * step), qk)
                if not ok:
                    break
                qk, y = qn, y + sign * step
            ends.append(y)
        hi, lo = ends
        return float(lo), float(hi)

    def down_rotation(self, yaw: float = 0.0, xy=None) -> np.ndarray:
        """World eef rotation for a table-top grasp with the fingers travelling along ``yaw``. On a rig with a grasp
        tilt the approach leans that far off vertical, to the side of the finger travel that faces away from the
        base as seen from ``xy``."""
        tilt = self.scene.rig.grasp_tilt
        if not tilt:
            return self.base[:3, :3] @ self.model.down_rotation(yaw - self.spec.base_yaw)
        if xy is not None and np.dot([np.sin(yaw), -np.cos(yaw)], np.asarray(xy, dtype=float)[:2] - self.base[:2, 3]) < 0:
            yaw += np.pi
        return self.base[:3, :3] @ self.model.down_rotation(yaw - self.spec.base_yaw, tilt)

    def command(self, q_target: np.ndarray, finger_target: float, dt: float) -> bool:
        """Move the joint and finger targets one control step towards the given ones; True while closing."""
        m, n, sc = self.model, self.n, self.scene
        q_target = np.clip(np.asarray(q_target[:n], dtype=np.float64), m.lower, m.upper)
        self.q[:n] += np.clip(q_target - self.q[:n], -sc.JOINT_SPEED * dt, sc.JOINT_SPEED * dt)
        self.entity.control_dofs_position(self.q[:n], self.motors)
        return self._fingers(float(np.clip(finger_target, 0.0, m.finger_max)), dt)

    def _fingers(self, target: float, dt: float) -> bool:
        sc, n = self.scene, self.n
        if self.finger_hold is not None:
            self.q[n:] = self.finger_hold
            self.entity.control_dofs_position(self.q[n:], self.fingers)
            return False
        if self.finger_mode == "force":
            if target <= self.q[n] + 1e-4:
                self.q[n:] = max(target, 0.0)
                return True
            self.finger_mode = "position"
            self.q[n:] = self.finger_opening()
        if target < self.q[n] - 1e-4 or (self.finger_closing and target <= self.q[n] + 1e-4):
            blocked = self.finger_opening() - self.q[n] > sc.CONTACT_LAG and -self.finger_speed() < sc.STALL_SPEED
            step = min(self.q[n] - max(target, 0.0), sc.CLOSE_SPEED * dt)
            self.q[n:] -= step
            self.finger_v, self.finger_closing = step / dt, True
            if blocked or self.q[n] <= 1e-3:
                self.finger_mode, self.finger_closing, self.finger_v = "force", False, 0.0
                if sc.settings.grip_position is not None:
                    self.entity.control_dofs_position(np.full(2, sc.settings.grip_position), self.fingers)
                elif sc.settings.grip_spring:
                    hold = self.finger_opening() - sc.settings.grip_force / self.finger_kp
                    self.entity.control_dofs_position(np.full(2, hold), self.fingers)
                else:
                    self.entity.control_dofs_force(np.full(2, -sc.settings.grip_force), self.fingers)
            else:
                self.entity.control_dofs_position(self.q[n:], self.fingers)
            return True
        self.finger_closing, self.finger_v = False, 0.0
        self.q[n:] += np.clip(target - self.q[n], -sc.FINGER_SPEED * dt, sc.FINGER_SPEED * dt)
        self.entity.control_dofs_position(self.q[n:], self.fingers)
        return False


class GenesisScene:
    CONTROL_DT = 0.05
    JOINT_SPEED = 1.6
    FINGER_SPEED = 0.08
    CLOSE_SPEED = 0.05
    CONTACT_LAG = 0.0015
    STALL_SPEED = 0.01
    env_idx = 0

    def __init__(self, settings: SimSettings, rig: Rig, cameras: dict[str, CameraPose | MountedCamera],
                 cam_size=(640, 480), render=True, video_size: int | None = None, backdrop: str | None = None,
                 wooden: bool | None = None, nyx: N.Nyx | None = None):
        ensure_init(settings.precision)
        s = self.settings = settings
        self.backdrop = None if backdrop is None else B.load(backdrop)
        self.rig = rig
        self.arms = [Arm(self, spec) for spec in rig.arms]
        self.cam_poses = dict(cameras) if render else {}
        self.nyx = nyx if render else None
        self.wooden = render if wooden is None else wooden
        self.cam_size = cam_size
        self.video_size = video_size
        self.handles = Handles()
        self.gs = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.CONTROL_DT, substeps=int(round(self.CONTROL_DT / s.substep_dt))),
            sph_options=gs.options.SPHOptions(particle_size=s.sph_particle_size, lower_bound=s.particle_lower,
                                              upper_bound=s.particle_upper),
            mpm_options=gs.options.MPMOptions(grid_density=s.mpm_grid_density, lower_bound=s.particle_lower,
                                              upper_bound=s.particle_upper, enable_CPIC=s.mpm_thin_walls),
            pbd_options=gs.options.PBDOptions(particle_size=s.pbd_particle_size, lower_bound=s.particle_lower,
                                              upper_bound=s.particle_upper),
            vis_options=gs.options.VisOptions(show_world_frame=False, shadow=True, plane_reflection=False,
                                              **self._lighting()),
            renderer=gs.renderers.Rasterizer(),
            show_viewer=False,
            **({} if s.ipc is None else {"coupler_options": gs.options.IPCCouplerOptions(**s.ipc)}),
            **({} if s.rigid is None else {"rigid_options": gs.options.RigidOptions(**s.rigid)}),
        )
        self.gs.sim.rod_solver.options.damping = s.rod_damping
        self.gs.sim.rod_solver.options.angular_damping = s.rod_angular_damping
        self._add_room()
        self._add_robot()

    def _lighting(self) -> dict:
        b = self.backdrop
        if b is None:
            return {"background_color": (0.86, 0.88, 0.92), "ambient_light": (0.25, 0.25, 0.25)}
        key = {"type": "directional", "dir": b.key_dir, "color": b.key_color, "intensity": b.key_intensity}
        return {"background_color": b.background, "ambient_light": b.ambient, "lights": [key]}

    def _add_room(self):
        self.gs.add_entity(gs.morphs.Plane(visualization=self.backdrop is None),
                           material=gs.materials.Rigid(needs_coup=False),
                           surface=gs.surfaces.Default(color=(0.78, 0.78, 0.8)))
        rig = self.rig
        (cx, cy), top = rig.table_center, rig.table_top_z
        hx, hy, hz = rig.table_half
        self.table = self.gs.add_entity(
            gs.morphs.Box(pos=(cx, cy, top - hz), size=(2 * hx, 2 * hy, 2 * hz), fixed=True,
                          visualization=not self.wooden),
            material=gs.materials.Rigid(needs_coup=True, coup_friction=self.settings.table_friction),
            surface=gs.surfaces.Default(color=(0.62, 0.48, 0.34)),
        )
        leg_h = top - 2 * hz
        legs = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                leg = trimesh.creation.box((0.05, 0.05, leg_h))
                leg.apply_translation((cx + sx * (hx - 0.04), cy + sy * (hy - 0.04), 0.5 * leg_h))
                legs.append(leg)
        if self.wooden:
            slab = trimesh.creation.box((2 * hx, 2 * hy, 2 * hz))
            slab.apply_translation((cx, cy, top - hz))
            self.add_visual_mesh("table_top_wood", W.mesh([slab], grain=0), None, surface=W.surface())
            self.add_visual_mesh("table_legs_wood", W.mesh(legs, grain=2), None, surface=W.surface())
        else:
            self.add_visual_mesh("table_legs", trimesh.util.concatenate(legs), (0.45, 0.34, 0.24))
        pedestals = []
        for spec in rig.arms:
            if spec.pedestal is not None:
                x, y, z = spec.base_pos
                pedestal = trimesh.creation.cylinder(radius=spec.pedestal, height=z)
                pedestal.apply_translation((x, y, 0.5 * z))
                pedestals.append(pedestal)
        if pedestals:
            self.add_visual_mesh("pedestal", trimesh.util.concatenate(pedestals), (0.2, 0.2, 0.22))
        risers = []
        for spec in rig.arms:
            if spec.riser is not None:
                (rx, ry), height, sink = spec.riser.half, spec.riser.height, spec.riser.sink
                riser = trimesh.creation.box((2 * rx, 2 * ry, height + sink))
                riser.apply_translation((0.0, 0.0, top + 0.5 * (height - sink) - spec.base_pos[2]))
                riser.apply_transform(spec.base())
                risers.append(riser)
        if risers:
            self.add_visual_mesh("risers", trimesh.util.concatenate(risers), (0.56, 0.57, 0.6))

    def add_backdrop(self):
        if self.backdrop is not None:
            for node in B.nodes(self.backdrop):
                self.gs.visualizer.context.add_node(node)

    def _add_robot(self):
        s = self.settings
        self._arm_entities = []
        for spec in self.rig.arms:
            m = spec.model
            named = {"fingers": m.finger_links, "gripper": (m.hand_link, *m.finger_links)}
            links = named.get(s.robot_coup_links, s.robot_coup_links)
            self._arm_entities.append(self.gs.add_entity(
                m.morph(s, spec.base_pos, spec.base_quat()),
                material=gs.materials.Rigid(needs_coup=s.robot_coupled, coup_friction=s.robot_friction,
                                            coup_links=links, coup_type=s.robot_coup_type,
                                            gravity_compensation=m.gravity_compensation,
                                            rho=None if s.ipc is None else m.ipc_density),
                surface=gs.surfaces.Smooth(),
            ))

    def add_visual_mesh(self, name: str, mesh: trimesh.Trimesh, color, pos=(0.0, 0.0, 0.0), surface=None):
        ent = self.gs.add_entity(
            gs.morphs.Mesh(file=G.cached_obj(mesh, name), pos=tuple(pos), fixed=True, collision=False,
                           convexify=False),
            material=gs.materials.Rigid(needs_coup=False),
            surface=surface or gs.surfaces.Default(color=tuple(color)),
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
        sizes = camera_sizes(self.cam_poses, self.cam_size, self.video_size)
        self.cameras = {key: self.gs.add_camera(**genesis_camera(self.cam_poses[key.split("/")[0]], res))
                        for key, res in sizes.items()}
        self.traced = {} if self.nyx is None else N.add_cameras(self, sizes)
        self.gs.build()
        self.add_backdrop()
        self.bind_arms()
        self.attach_cameras(self.cameras, self.cam_poses)
        self.sim_time = 0.0
        return self

    def bind_arms(self):
        """Hand each arm its built entity (gains, link handles)."""
        for arm, entity in zip(self.arms, self._arm_entities):
            arm.bind(entity)

    def arm(self, key: int | str | None) -> Arm:
        return self.arms[self.rig.arm_index(key)]

    def link_pose(self, link) -> np.ndarray:
        return transform(wxyz_to_mat(to_np(link.get_quat()).reshape(-1)), to_np(link.get_pos()).reshape(-1))

    def per_arm(self, q_target, finger_target) -> tuple[list, list]:
        """A ``control_step`` target as one joint vector and one opening per arm."""
        return ([q_target], [finger_target]) if len(self.arms) == 1 else (list(q_target), list(finger_target))

    def control_step(self, q_target, finger_target):
        """Advance one 20 Hz control step (a single Genesis step) toward each arm's joint target and per-finger
        opening [m]. A single-arm rig takes one joint vector and one opening, a rig with several arms a sequence of
        each, in the rig's arm order."""
        dt = self.CONTROL_DT
        q_target, finger_target = self.per_arm(q_target, finger_target)
        closing = [arm.command(q, f, dt) for arm, q, f in zip(self.arms, q_target, finger_target)]
        for arm, c in zip(self.arms, closing):
            if hasattr(arm.grasp_handler, "before_step"):
                arm.grasp_handler.before_step(arm, c)
        self.gs.step()
        self.sim_time += dt
        for arm, c in zip(self.arms, closing):
            if arm.grasp_handler is not None:
                arm.grasp_handler(arm, c)

    def positions(self, name: str) -> np.ndarray:
        return self.handles.positions[name]()

    def camera_link(self, cam: MountedCamera):
        """The link that carries a mounted camera, on the arm its ``robot`` names (the first arm by default); also
        before the build, for the Nyx sensors."""
        return self._arm_entities[self.rig.arm_index(cam.robot)].get_link(cam.link)

    def attach_cameras(self, cameras: dict, poses: dict):
        for key, cam in cameras.items():
            p = poses[key.split("/")[0]]
            if isinstance(p, MountedCamera):
                cam.attach(self.camera_link(p), p.offset())

    def camera_pose(self, name: str) -> CameraPose:
        """World pose of a camera now: a mounted one is where its link carries it."""
        p = self.cam_poses[name.split("/")[0]]
        return p.at(self.link_pose(self.camera_link(p))) if isinstance(p, MountedCamera) else p

    def render(self, name: str, depth: bool = False):
        traced = self.traced.get(name)
        if traced is not None and not depth:
            return N.read(traced, self.env_idx)
        if isinstance(self.cam_poses[name.split("/")[0]], MountedCamera):
            self.cameras[name].move_to_attach()
        out = self.cameras[name].render(rgb=True, depth=depth)
        rgb = to_np(out[0]) if traced is None else N.read(traced, self.env_idx)
        if not depth:
            return rgb
        return rgb, to_np(out[1]).astype(np.float32)
