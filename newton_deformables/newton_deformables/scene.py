"""Newton scene: kinematic Franka FR3 + table + MPM deformables (SolverImplicitMPM).

The arm is position controlled (kinematic): joint targets are tracked under a joint
speed limit and the resulting link motion is fed to MPM as moving colliders. Two
grasp mechanisms mirror DaXBench's grippers:

* rigid attachments (bowls) follow the TCP with a fixed offset;
* deformable grasps pin the particles between the finger pads to the TCP while the
  gripper is closed on them (they become density-0 kinematic MPM particles).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverImplicitMPM

from . import franka as F
from .materials import Material


@wp.kernel
def _pin_particles(
    ids: wp.array[int],
    local: wp.array[wp.vec3],
    tcp: wp.transform,
    tcp_prev: wp.transform,
    inv_dt: float,
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
):
    i = wp.tid()
    p = wp.transform_point(tcp, local[i])
    p0 = wp.transform_point(tcp_prev, local[i])
    q[ids[i]] = p
    qd[ids[i]] = (p - p0) * inv_dt


@wp.kernel
def _pin_bodies(
    ids: wp.array[int],
    offsets: wp.array[wp.transform],
    tcp: wp.transform,
    tcp_prev: wp.transform,
    inv_dt: float,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    X = wp.transform_multiply(tcp, offsets[i])
    X0 = wp.transform_multiply(tcp_prev, offsets[i])
    body_q[ids[i]] = X
    v = (wp.transform_get_translation(X) - wp.transform_get_translation(X0)) * inv_dt
    dq = wp.transform_get_rotation(X) * wp.quat_inverse(wp.transform_get_rotation(X0))
    axis = wp.vec3(0.0)
    angle = float(0.0)
    wp.quat_to_axis_angle(dq, axis, angle)
    if angle > wp.pi:
        angle = angle - 2.0 * wp.pi
    body_qd[ids[i]] = wp.spatial_vector(v, axis * angle * inv_dt)


@wp.kernel
def _table_guard(q: wp.array[wp.vec3], qd: wp.array[wp.vec3], mass: wp.array[float], top: float, hx: float, hy: float):
    i = wp.tid()
    p = q[i]
    if mass[i] > 0.0 and p[2] < top and wp.abs(p[0]) < hx and wp.abs(p[1]) < hy and p[2] > top - 0.06:
        q[i] = wp.vec3(p[0], p[1], top + 0.002)
        v = qd[i]
        qd[i] = wp.vec3(v[0], v[1], wp.max(v[2], 0.0))


def _xform(T: np.ndarray) -> wp.transform:
    q = F.mat_to_wxyz(T[:3, :3])
    return wp.transform(wp.vec3(*T[:3, 3]), wp.quat(q[1], q[2], q[3], q[0]))


@dataclass
class MPMSettings:
    voxel_size: float = 0.01
    substeps: int = 4
    max_iterations: int = 40
    tolerance: float = 1.0e-5
    max_active_cells: int = 8192
    strain_basis: str = "P1d"
    integration_scheme: str = "gimp"
    collider_basis: str = "pic27"
    finger_adhesion: float = 0.0
    project_outside: bool = True
    project_gap: float | None = None
    carry_residual_strain: str = "unconverged"
    warmstart_mode: str = "particles"


@dataclass
class ParticleGroup:
    name: str
    material: Material
    start: int
    count: int

    @property
    def slice(self):
        return slice(self.start, self.start + self.count)


class DeformableScene:
    """One Newton model holding the robot, table, rigid props and MPM particles."""

    CONTROL_DT = 0.05
    JOINT_SPEED = 1.6
    FINGER_SPEED = 0.08

    def __init__(self, device: str | None = None, mpm: MPMSettings | None = None):
        self.device = wp.get_device(device)
        self.mpm = mpm or MPMSettings()
        self.builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        SolverImplicitMPM.register_custom_attributes(self.builder)
        self.groups: list[ParticleGroup] = []
        self._particles: list[np.ndarray] = []
        self._particle_mats: list[Material] = []
        self._spacings: list[float] = []
        self.rigid_attach: dict[int, np.ndarray] = {}
        self.body_names: dict[str, int] = {}
        self.static_shapes: dict[str, int] = {}
        self._add_robot()
        self._add_table()

    def _add_robot(self):
        b = self.builder
        asset = newton.utils.download_asset("franka_emika_panda")
        b.add_urdf(
            str(asset / "urdf" / "fr3_franka_hand.urdf"),
            xform=wp.transform(wp.vec3(*F.BASE_POS), wp.quat_identity()),
            floating=False,
            enable_self_collisions=False,
            collapse_fixed_joints=True,
        )
        self.robot_bodies = list(range(b.body_count))
        self.finger_bodies = [self.robot_bodies[-2], self.robot_bodies[-1]]
        for i in range(b.shape_count):
            if b.shape_body[i] in self.finger_bodies:
                b.shape_material_mu[i] = 1.0
        vis = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        b.add_shape_cylinder(-1, xform=wp.transform(wp.vec3(F.BASE_POS[0], 0.0, 0.5 * F.BASE_POS[2]), wp.quat_identity()),
                             radius=0.09, half_height=0.5 * F.BASE_POS[2], cfg=vis, color=(0.2, 0.2, 0.22))

    def _add_table(self):
        b = self.builder
        top = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.6, has_shape_collision=False)
        hx, hy, hz = F.TABLE_HALF
        self.static_shapes["table"] = b.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.0, 0.0, F.TABLE_TOP_Z - hz), wp.quat_identity()), hx=hx, hy=hy, hz=hz,
            cfg=top, color=(0.62, 0.48, 0.34))
        vis = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        leg_h = 0.5 * (F.TABLE_TOP_Z - 2 * hz)
        for sx in (-1, 1):
            for sy in (-1, 1):
                b.add_shape_box(-1, xform=wp.transform(wp.vec3(sx * (hx - 0.04), sy * (hy - 0.04), leg_h), wp.quat_identity()),
                                hx=0.025, hy=0.025, hz=leg_h, cfg=vis, color=(0.45, 0.34, 0.24))
        floor = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.6, has_shape_collision=False)
        b.add_ground_plane(cfg=floor)

    def add_particles(self, name: str, points: np.ndarray, spacing: float, material: Material) -> ParticleGroup:
        start = sum(len(p) for p in self._particles)
        g = ParticleGroup(name, material, start, len(points))
        self._particles.append(np.asarray(points, dtype=np.float32))
        self._particle_mats.append(material)
        self._spacings.append(spacing)
        self.groups.append(g)
        return g

    def add_static_mesh(self, name: str, verts, tris, pos, color, mu=0.4):
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=mu, has_shape_collision=False)
        mesh = newton.Mesh(verts, tris)
        self.static_shapes[name] = self.builder.add_shape_mesh(
            -1, xform=wp.transform(wp.vec3(*pos), wp.quat_identity()), mesh=mesh, cfg=cfg, color=color, label=name)
        return self.static_shapes[name]

    def add_kinematic_mesh(self, name: str, verts, tris, color, mu=0.4) -> int:
        body = self.builder.add_body(is_kinematic=True, label=name, mass=0.0)
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=mu, has_shape_collision=False)
        self.builder.add_shape_mesh(body, mesh=newton.Mesh(verts, tris), cfg=cfg, color=color, label=name)
        self.body_names[name] = body
        return body

    def finalize(self):
        b = self.builder
        for pts, mat, sp in zip(self._particles, self._particle_mats, self._spacings):
            n = len(pts)
            b.add_particles(
                pos=[wp.vec3(*p) for p in pts],
                vel=[wp.vec3(0.0)] * n,
                mass=[mat.density * sp**3] * n,
                radius=[0.5 * sp] * n,
            )
        self.model = b.finalize(device=self.device)
        m = self.model
        n = m.particle_count
        fields = ["young_modulus", "poisson_ratio", "friction", "yield_pressure", "tensile_yield_ratio",
                  "yield_stress", "viscosity", "damping", "hardening"]
        vals = {f: np.zeros(n, dtype=np.float32) for f in fields}
        self.particle_color = np.zeros((n, 3), dtype=np.float32)
        for g in self.groups:
            for f in fields:
                vals[f][g.slice] = getattr(g.material, f)
            self.particle_color[g.slice] = g.material.color
        for f in fields:
            getattr(m.mpm, f).assign(vals[f])
        self.particle_mass0 = m.particle_mass.numpy().copy()
        self.render_scale = np.ones(n, dtype=np.float32)
        for g in self.groups:
            self.render_scale[g.slice] = g.material.render_scale

        cfg = SolverImplicitMPM.Config()
        s = self.mpm
        cfg.voxel_size = s.voxel_size
        cfg.grid_type = "sparse"
        cfg.max_iterations = s.max_iterations
        cfg.tolerance = s.tolerance
        cfg.max_active_cell_count = s.max_active_cells
        cfg.max_leaf_node_count = s.max_active_cells // 4
        cfg.max_lower_node_count = 1024
        cfg.max_upper_node_count = 64
        cfg.strain_basis = s.strain_basis
        cfg.integration_scheme = s.integration_scheme
        cfg.collider_basis = s.collider_basis
        cfg.carry_residual_strain = s.carry_residual_strain
        cfg.warmstart_mode = s.warmstart_mode
        self.solver = SolverImplicitMPM(m, cfg)
        shape_body = m.shape_body.numpy()
        flags = m.shape_flags.numpy()
        skip = set(getattr(self, 'no_collide_bodies', []))
        coll = sorted({int(shape_body[i]) for i in range(m.shape_count) if flags[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES) and int(shape_body[i]) not in skip})
        adhesion = [s.finger_adhesion if bid in self.finger_bodies else 0.0 for bid in coll]
        self.solver.setup_collider(collider_body_ids=coll, collider_adhesion=adhesion,
                                   body_mass=wp.zeros(m.body_count, dtype=float, device=self.device))
        self.state = m.state()
        self._jq = wp.zeros(m.joint_coord_count, dtype=float, device=self.device)
        self._jqd = wp.zeros(m.joint_dof_count, dtype=float, device=self.device)
        self.robot_articulation = wp.array([0], dtype=int, device=self.device)
        self.q = np.zeros(9)
        self.sim_time = 0.0
        self.grasped: np.ndarray | None = None
        self._grasp_local: wp.array | None = None
        self._grasp_ids: wp.array | None = None
        self.finger_blocked = False
        self._rigid_ids = None
        self._rigid_offsets = None
        return self

    def set_rigid_attachments(self, attach: dict[int, np.ndarray]):
        """attach: body id -> 4x4 pose of the body in the TCP frame."""
        self.rigid_attach = dict(attach)
        if attach:
            self._rigid_ids = wp.array(list(attach), dtype=int, device=self.device)
            self._rigid_offsets = wp.array([_xform(T) for T in attach.values()], dtype=wp.transform, device=self.device)
        else:
            self._rigid_ids = None

    def place_body(self, body: int, T_world: np.ndarray):
        bq = self.state.body_q.numpy()
        x = _xform(T_world)
        bq[body] = np.array([*x.p, *x.q])
        self.state.body_q.assign(bq)

    def tcp_world(self, q: np.ndarray | None = None) -> np.ndarray:
        T = F.tcp_pose_base(self.q if q is None else q)
        T[:3, 3] += F.BASE_POS
        return T

    def reset_robot(self, q7: np.ndarray, finger: float = F.FINGER_MAX):
        self.q[:7] = q7
        self.q[7:] = finger
        self._apply_fk(self.q, np.zeros(9), self.tcp_world(), 1.0)

    def reset_solver(self):
        self.solver.reset(self.state)
        self.sim_time = 0.0

    def _apply_fk(self, q, qd, tcp_prev, dt):
        jq = np.zeros(self.model.joint_coord_count)
        jq[:9] = q
        jqd = np.zeros(self.model.joint_dof_count)
        jqd[:9] = qd
        self._jq.assign(jq)
        self._jqd.assign(jqd)
        newton.eval_fk(self.model, self._jq, self._jqd, self.state, indices=self.robot_articulation)
        tcp = _xform(self.tcp_world(q))
        prev = _xform(tcp_prev)
        if self._rigid_ids is not None:
            wp.launch(_pin_bodies, dim=len(self.rigid_attach),
                      inputs=[self._rigid_ids, self._rigid_offsets, tcp, prev, 1.0 / dt],
                      outputs=[self.state.body_q, self.state.body_qd], device=self.device)
        if self._grasp_ids is not None:
            wp.launch(_pin_particles, dim=self._grasp_ids.shape[0],
                      inputs=[self._grasp_ids, self._grasp_local, tcp, prev, 1.0 / dt],
                      outputs=[self.state.particle_q, self.state.particle_qd], device=self.device)

    def _particles_between_fingers(self, opening: float) -> np.ndarray:
        T = self.tcp_world()
        pq = self.state.particle_q.numpy()
        local = (pq - T[:3, 3]) @ T[:3, :3]
        inside = (np.abs(local[:, 1]) < 0.012) & (local[:, 2] > -0.045) & (local[:, 2] < 0.03) & \
                 (np.abs(local[:, 0]) < opening + 0.004)
        return np.nonzero(inside)[0]

    def _grasp(self, ids: np.ndarray):
        T = self.tcp_world()
        pq = self.state.particle_q.numpy()[ids]
        local = (pq - T[:3, 3]) @ T[:3, :3]
        self.grasped = ids
        self._grasp_ids = wp.array(ids.astype(np.int32), dtype=int, device=self.device)
        self._grasp_local = wp.array(local.astype(np.float32), dtype=wp.vec3, device=self.device)
        mass = self.particle_mass0.copy()
        mass[ids] = 0.0
        self.model.particle_mass.assign(mass)
        self.solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)

    def _release(self):
        self.grasped = None
        self._grasp_ids = None
        self._grasp_local = None
        self.model.particle_mass.assign(self.particle_mass0)
        self.solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)

    def control_step(self, q_target: np.ndarray, finger_target: float):
        """Advance one 20 Hz control step toward a 7-joint target and per-finger opening [m]."""
        s = self.mpm
        dt = self.CONTROL_DT / s.substeps
        q_target = np.clip(np.asarray(q_target[:7], dtype=np.float64), F.JOINT_LOWER, F.JOINT_UPPER)
        finger_target = float(np.clip(finger_target, 0.0, F.FINGER_MAX))
        for _ in range(s.substeps):
            q_new = self.q.copy()
            dq = q_target - self.q[:7]
            q_new[:7] += np.clip(dq, -self.JOINT_SPEED * dt, self.JOINT_SPEED * dt)
            f = self.q[7]
            closing = finger_target < f - 1e-6
            if finger_target > f + 1e-6 and self.grasped is not None:
                self._release()
                self.finger_blocked = False
            if closing and not self.rigid_attach:
                if self.grasped is None:
                    ids = self._particles_between_fingers(f)
                    if len(ids):
                        T = self.tcp_world()
                        local = (self.state.particle_q.numpy()[ids] - T[:3, 3]) @ T[:3, :3]
                        contact = float(np.max(np.abs(local[:, 0])))
                        if f - self.FINGER_SPEED * dt <= max(0.5 * contact, 0.003):
                            self._grasp(ids)
                            self.finger_blocked = True
                if self.finger_blocked:
                    finger_target = f
            if self.rigid_attach:
                finger_target = f
            step = np.clip(finger_target - f, -self.FINGER_SPEED * dt, self.FINGER_SPEED * dt)
            q_new[7:] = f + step
            qd = (q_new - self.q) / dt
            prev = self.tcp_world()
            self.q = q_new
            self._apply_fk(self.q, qd, prev, dt)
            self.solver.step(self.state, self.state, None, None, dt)
            if s.project_outside:
                self.solver.project_outside(self.state, self.state, dt, gap=s.project_gap)
            wp.launch(_table_guard, dim=self.model.particle_count,
                      inputs=[self.state.particle_q, self.state.particle_qd, self.model.particle_mass,
                              F.TABLE_TOP_Z, F.TABLE_HALF[0], F.TABLE_HALF[1]], device=self.device)
            self.sim_time += dt
        self.solver.check_sparse_grid_rebuild_status()

    def group_positions(self, name: str) -> np.ndarray:
        g = next(g for g in self.groups if g.name == name)
        return self.state.particle_q.numpy()[g.slice]
