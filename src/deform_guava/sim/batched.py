"""Many episodes of one task in one Genesis scene with ``n_envs=B``.

``BatchCore`` builds the task's scene once with ``n_envs=B`` and gives each environment ``i`` a ``SceneView`` (the
``GenesisScene`` surface: positions, measured q, finger logic, link poses, cameras of env ``i``) and an ``EnvView``
(the ``GenesisRoboEnv`` surface guava and the scripted demos drive). Each env has its own task instance built with
its own seed: the task builds against a proxy that records its entities, the scene is built from env 0's record,
and every other env is moved to its own layout (rigid poses, rod vertices, MPM particles) after the build.
Every arm of the rig is one entity across the envs, driven with each env's own joint and finger targets. With
``nyx`` each traced camera is one Nyx sensor that path traces every env in one pass; env ``i`` reads its own frame.

Episodes run in their own threads and the thread that built the core steps the scene (``run``). A thread's
``env.step`` submits its control target and waits; the scene steps once every running episode has submitted a
target or is waiting on the model (``io``), and envs without a submitted target hold their last one. With
``pause_while_thinking`` the scene only steps when no episode is waiting on the model. With ``lockstep`` a model
decision (``decision``) waits until every running episode wants one, so they reach the model server together.
Every Genesis call is made on the stepping thread: calls from episode threads are queued to it.
"""
from __future__ import annotations

import inspect
import threading
import time
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch

import genesis as gs

from .backdrop import choose as choose_backdrop
from .camera import camera_sizes, genesis_camera
from .env import GenesisRoboEnv, task_cameras
from .kinematics import mat_to_wxyz, transform, wxyz_to_mat
from .nyx import Nyx
from .nyx import add_cameras as add_traced
from .rig import RIGS
from .scene import Arm, GenesisScene, Handles, ensure_init, to_np
from .tasks import TASKS, make_task
from .tasks.base import Task, per_arm


class NotBatchable(RuntimeError):
    pass


_INFO_SETTERS = {"set_dofs_kp", "set_dofs_kv", "set_dofs_force_range", "set_dofs_armature", "set_dofs_damping",
                 "set_dofs_stiffness", "set_dofs_frictionloss", "set_friction", "set_mass_shift", "set_COM_shift"}
_INDEX_FIRST = {"set_vertex_constraints", "remove_vertex_constraints", "update_constraint_targets"}


def _unwrap(x):
    if isinstance(x, (EnvEntity, EnvLink)):
        return x._real
    if isinstance(x, (list, tuple)) and any(isinstance(v, (EnvEntity, EnvLink)) for v in x):
        return type(x)(_unwrap(v) for v in x)
    return x


def _batched(x):
    if isinstance(x, torch.Tensor):
        return x[None]
    return np.asarray(x)[None]


class _Wrapped:
    """A Genesis object seen from env ``i``: getters return env i's slice, setters and controls act on env i only."""

    def __init__(self, core: "BatchCore", i: int):
        object.__setattr__(self, "_core", core)
        object.__setattr__(self, "_i", i)

    @property
    def _real(self):
        raise NotImplementedError

    def __getattr__(self, name):
        real = self._real
        attr = getattr(real, name)
        if name == "links":
            return [EnvLink(self._core, self._i, link) for link in attr]
        if name in ("base_link",):
            return EnvLink(self._core, self._i, attr)
        if not callable(attr):
            return attr
        if name == "get_link":
            return lambda *a, **k: EnvLink(self._core, self._i, attr(*a, **k))
        try:
            params = inspect.signature(attr).parameters
        except (TypeError, ValueError):
            params = {}
        core, i = self._core, self._i
        if name == "get_contacts":
            def contacts(*a, **k):
                k = {n: getattr(v, "_real", v) for n, v in k.items()}
                c = core.call(lambda: attr(*a, **k))
                if c is None:
                    return None
                m = c.pop("valid_mask")[i]
                return {n: None if v is None else v[i][m] for n, v in c.items()}
            return contacts

        if "envs_idx" in params:
            if name in _INFO_SETTERS:
                return lambda *a, **k: core.call(lambda: attr(*map(_unwrap, a), **k))
            if name.startswith("get_"):
                return lambda *a, **k: core.call(lambda: attr(*map(_unwrap, a), envs_idx=[i], **k)[0])

            def setter(*a, **k):
                a = [_unwrap(v) for v in a]
                k = {n: _unwrap(v) for n, v in k.items()}
                if a and name not in _INDEX_FIRST and not hasattr(a[0], "idx") and not isinstance(a[0], (int, float)):
                    a[0] = _batched(a[0])
                core.on_env_call(i, real, name, a, k)
                return core.call(lambda: attr(*a, envs_idx=[i], **k))
            return setter
        if name.startswith("get_"):
            return lambda *a, **k: core.call(lambda: attr(*map(_unwrap, a), **k)[i])
        raise NotBatchable(f"{type(real).__name__}.{name} has no per-env form")


class EnvEntity(_Wrapped):
    """Entity ``k`` of the scene seen from env ``i``; ``k`` is bound to a real entity once the scene is built."""

    def __init__(self, core, i, k):
        super().__init__(core, i)
        object.__setattr__(self, "_k", k)

    @property
    def _real(self):
        ents = self._core.entities
        if self._k >= len(ents):
            raise NotBatchable("task touched an entity before the scene was built")
        return ents[self._k]


class EnvLink(_Wrapped):
    def __init__(self, core, i, link):
        super().__init__(core, i)
        object.__setattr__(self, "_link", link)

    @property
    def _real(self):
        return self._link


class _ArmProxy(_Wrapped):
    """Arm j of env i for ``GenesisScene``'s control code: control calls are recorded and sent batched with the
    other envs' at the next step; measured q is the per-step cache."""

    def __init__(self, core, i, view, j):
        super().__init__(core, i)
        object.__setattr__(self, "_view", view)
        object.__setattr__(self, "_j", j)

    @property
    def _real(self):
        return self._core.scene.arms[self._j].entity

    def control_dofs_position(self, position, dofs_idx_local=None):
        v, j = np.asarray(position, dtype=np.float64).reshape(-1).copy(), self._j
        n = self._view.arms[j].n
        if dofs_idx_local is None:
            self._view.arm_cmd[j], self._view.finger_cmd[j] = v[:n], ("pos", v[n:])
        elif len(dofs_idx_local) == n:
            self._view.arm_cmd[j] = v
        else:
            self._view.finger_cmd[j] = ("pos", v)

    def control_dofs_force(self, force, dofs_idx_local=None):
        if dofs_idx_local is None or len(dofs_idx_local) != 2:
            raise NotBatchable("force control of the arm joints")
        self._view.finger_cmd[self._j] = ("force", np.asarray(force, dtype=np.float64).reshape(-1).copy())

    def get_dofs_position(self, dofs_idx_local=None):
        q = self._core.q_cache[self._j][self._i].copy()
        return q if dofs_idx_local is None else q[np.asarray(dofs_idx_local)]

    def get_dofs_velocity(self, dofs_idx_local=None):
        dq = self._core.dq_cache[self._j][self._i].copy()
        return dq if dofs_idx_local is None else dq[np.asarray(dofs_idx_local)]

    def set_qpos(self, qpos, qs_idx_local=None, **k):
        core, i, j = self._core, self._i, self._j

        def run():
            core.scene.arms[j].entity.set_qpos(_batched(qpos), qs_idx_local, envs_idx=[i], **k)
            core.refresh_q(i)
        core.call(run)


class _Record:
    def __init__(self, kind, args, kwargs):
        self.kind, self.args, self.kwargs = kind, args, kwargs

    @property
    def morph(self):
        return self.args[0] if self.args else self.kwargs.get("morph")

    @property
    def verts(self):
        return np.asarray(self.kwargs["vertices"], dtype=np.float64)

    @property
    def rest(self):
        """The rod's rest vertices: the given rest shape, else its initial vertices."""
        r = self.kwargs.get("rest_vertices")
        return self.verts if r is None else np.asarray(r, dtype=np.float64)


class _GsProxy:
    """``scene.gs`` for a view: records ``add_entity`` / ``add_rod`` while the task builds, forwards the few runtime
    calls tasks make (weld constraints) to env i."""

    def __init__(self, core, i, records):
        self._core, self._i, self._records = core, i, records
        self.sim = SimpleNamespace(rod_solver=_RodProxy(self), rigid_solver=_RigidProxy(self))

    def add_entity(self, *args, **kwargs):
        self._records.append(_Record("entity", args, kwargs))
        return EnvEntity(self._core, self._i, len(self._records) - 1)

    def __getattr__(self, name):
        raise NotBatchable(f"task uses gs.Scene.{name} on a batched scene")


class _RodProxy:
    def __init__(self, gs_proxy):
        self._p = gs_proxy

    def add_rod(self, **kwargs):
        self._p._records.append(_Record("rod", (), kwargs))
        return EnvEntity(self._p._core, self._p._i, len(self._p._records) - 1)


class _RigidProxy:
    def __init__(self, gs_proxy):
        self._p = gs_proxy

    def add_weld_constraint(self, link1_idx, link2_idx):
        core, i = self._p._core, self._p._i
        core.welds[i].append((link1_idx, link2_idx))
        core.call(lambda: core.scene.gs.sim.rigid_solver.add_weld_constraint(link1_idx, link2_idx, envs_idx=[i]))


class SceneView(GenesisScene):
    """``GenesisScene`` of env i in a batched scene, with every arm of the rig (the finger state machines and the
    robot helpers are inherited). ``arm_cmd`` and ``finger_cmd`` hold each arm's recorded control call, ``hold`` the
    per-arm (joints, finger) target the env holds until it submits another."""

    def __init__(self, core: "BatchCore", i: int, settings, records):
        self._core, self.i = core, i
        self.settings = settings
        self.rig = core.rig
        self.arms = [Arm(self, spec) for spec in core.rig.arms]
        self.cam_poses = core.cam_poses
        self.cam_size = core.cam_size
        self.handles = Handles()
        self.gs = _GsProxy(core, i, records)
        self.sim_time = 0.0
        self.arm_cmd = [np.zeros(a.n) for a in self.arms]
        self.finger_cmd = [("pos", np.full(2, a.model.finger_max)) for a in self.arms]
        self.hold = ([np.zeros(a.n) for a in self.arms], [a.model.finger_max for a in self.arms])

    def _attach(self):
        core, i = self._core, self.i
        for j, (arm, real) in enumerate(zip(self.arms, core.scene.arms)):
            arm.entity = _ArmProxy(core, i, self, j)
            arm.hand = EnvLink(core, i, real.hand)
            arm.tcp_link = None if real.tcp_link is None else EnvLink(core, i, real.tcp_link)
            arm.left_finger = EnvLink(core, i, real.left_finger)
            arm.right_finger = EnvLink(core, i, real.right_finger)
            arm.finger_kp = real.finger_kp
            q, n = core.q_cache[j][i], arm.n
            arm.q = q.copy()
            self.arm_cmd[j], self.finger_cmd[j] = q[:n].copy(), ("pos", q[n:].copy())
        self.table = EnvLink(core, i, core.scene.table)
        self.cameras, self.traced, self.env_idx = core.cameras[i], core.traced, i
        self.hold = ([a.q[:a.n].copy() for a in self.arms], [float(a.q[a.n]) for a in self.arms])

    def build(self):
        raise RuntimeError("a SceneView is built by its BatchCore")

    def camera_link(self, cam):
        return EnvLink(self._core, self.i, self._core.scene.camera_link(cam))

    def pre_step(self, q_targets, finger_targets) -> list[bool]:
        closing = [arm.command(q, f, self.CONTROL_DT) for arm, q, f in zip(self.arms, q_targets, finger_targets)]
        for arm, c in zip(self.arms, closing):
            if hasattr(arm.grasp_handler, "before_step"):
                arm.grasp_handler.before_step(arm, c)
        return closing

    def post_step(self, closing: list[bool]):
        self.sim_time += self.CONTROL_DT
        for arm, c in zip(self.arms, closing):
            if arm.grasp_handler is not None:
                arm.grasp_handler(arm, c)

    def control_step(self, q_target, finger_target):
        qs, fs = self.per_arm(q_target, finger_target)
        self._core.submit(self.i, ([np.array(q, dtype=np.float64) for q in qs], [float(f) for f in fs]))

    def render(self, name: str, depth: bool = False):
        return self._core.call(lambda: GenesisScene.render(self, name, depth))


class EnvView(GenesisRoboEnv):
    """``GenesisRoboEnv`` of env i: ``reset`` re-lays out env i for the seed instead of building a new scene."""

    def __init__(self, core: "BatchCore", i: int, cfg=None):
        super().__init__(core.tasks[i], cfg, core.cam_size[0], core.cam_size[1], core.render, core.video_size)
        self._core, self.i = core, i
        self.scene = core.views[i]

    def reset(self, seed: int | None = None) -> dict:
        inits = self._core.prepare(self.i, seed)
        self.task, self.scene = self._core.tasks[self.i], self._core.views[self.i]
        return self.start(inits)

    def close(self):
        return None


class _Slot:
    __slots__ = ("state", "pending", "env")

    def __init__(self):
        self.state, self.pending, self.env = "idle", None, None


def _rigid_pose(morph):
    q = morph.quat if morph.quat is not None else (1.0, 0.0, 0.0, 0.0)
    return transform(wxyz_to_mat(np.asarray(q, dtype=np.float64)), np.asarray(morph.pos, dtype=np.float64))


def _morph_key(rec):
    if rec.kind == "rod":
        k = dict(rec.kwargs)
        k.pop("vertices")
        return ("rod", tuple(sorted((a, repr(b)) for a, b in k.items() if a != "surface")))
    m = rec.morph
    dump = m.model_dump(exclude={"pos", "quat", "euler", "batch_fixed_verts", "lower", "upper"})
    mat = rec.kwargs.get("material", rec.args[1] if len(rec.args) > 1 else None)
    return ("entity", type(m).__name__, repr(sorted(dump.items(), key=lambda kv: kv[0])), type(mat).__name__)


def _rod_rest_signature(verts):
    e = np.diff(verts, axis=0)
    ln = np.linalg.norm(e, axis=1)
    t = e / ln[:, None]
    cos = np.clip(np.sum(t[1:] * t[:-1], axis=1), -1.0, 1.0)
    return ln, np.arccos(cos)


class BatchCore:
    """One Genesis scene with ``n_envs`` envs of one task, on its own rig or on ``rig``; see the module docstring."""

    def __init__(self, task_name: str, seeds, cameras=None, cam_size=(640, 480), render=True,
                 pause_while_thinking=False, layout_seeds=None, lockstep=False, video_size: int | None = None,
                 backdrop: str | None = "auto", rig: str | None = None, nyx: Nyx | None = None):
        self.task_name, self.task_rig = task_name, rig
        self.nyx = nyx if render else None
        self.traced: dict = {}
        self.B = len(seeds)
        self.cam_size, self.render, self.video_size = tuple(cam_size), render, video_size
        self.backdrop = choose_backdrop(backdrop, seeds[0]) if render else None
        self.pause_while_thinking = pause_while_thinking
        self.lockstep = lockstep
        self.decision_rounds: list[int] = []
        probe = self.new_task()
        self.settings = probe.sim_settings()
        if self.settings.ipc is not None:
            raise NotBatchable(f"{task_name} uses the IPC coupler (pyuipc); run it with the per-process pool")
        self.rig = RIGS[probe.rig]
        poses = task_cameras(probe)
        names = list(poses) if cameras is None else list(cameras)
        self.cam_poses = {n: poses[n] for n in names} if render else {}
        ensure_init(self.settings.precision)
        self.entities: list = []
        self.cameras: list[dict] = [{} for _ in range(self.B)]
        self.welds: list[list] = [[] for _ in range(self.B)]
        self.attachments: list[list] = [[] for _ in range(self.B)]
        self.constrained: list[set] = [set() for _ in range(self.B)]
        self.cv = threading.Condition(threading.RLock())
        self.rpc: deque = deque()
        self.slots = [_Slot() for _ in range(self.B)]
        self.local = threading.local()
        self.stepper = threading.current_thread()
        self.error: BaseException | None = None
        self.steps = 0
        self.step_seconds = 0.0
        self.tasks, self.views, self.rngs, self.records = [], [], [], []
        self.fresh = list(seeds)
        for i, seed in enumerate(seeds):
            self._dry_build(i, seed)
        varying = self._varying(list(seeds) + list(layout_seeds or []))
        self._build_scene(varying)
        for i in range(self.B):
            self._lay_out(i)
        self.init_state = self.scene.gs.get_state()
        self.envs = [EnvView(self, i) for i in range(self.B)]
        for i, e in enumerate(self.envs):
            self.slots[i].env = e

    def new_task(self) -> Task:
        return make_task(self.task_name, self.task_rig)

    def _dry_build(self, i, seed, rebind=False):
        task: Task = self.new_task()
        records: list[_Record] = []
        view = SceneView(self, i, self.settings, records)
        rng = np.random.default_rng(seed)
        task.build(view, rng)
        if rebind:
            self._check_structure(records)
            view._attach()
        else:
            if task.sim_settings() != self.settings:
                raise NotBatchable("sim settings differ between seeds")
        if i < len(self.tasks):
            self.tasks[i], self.views[i], self.rngs[i], self.records[i] = task, view, rng, records
        else:
            self.tasks.append(task)
            self.views.append(view)
            self.rngs.append(rng)
            self.records.append(records)
        return records

    def _check_structure(self, records):
        ref = self.records_template
        if len(records) != len(ref) or any(_morph_key(a) != _morph_key(b) for a, b in zip(records, ref)):
            raise NotBatchable(f"{self.task_name}: the entities a seed builds differ from the batch template")
        for k, (a, b) in enumerate(zip(records, ref)):
            if a.kind == "rod":
                la, ka = _rod_rest_signature(a.rest)
                lb, kb = _rod_rest_signature(b.rest)
                if np.abs(la - lb).max() > 1e-9 or np.abs(ka - kb).max() > 1e-6:
                    raise NotBatchable(f"{self.task_name}: rod rest shape depends on the seed (rod rest state is "
                                       "shared by all envs)")
            elif a.kind == "entity" and k not in self.varying and not np.allclose(
                    _rigid_pose(a.morph), _rigid_pose(b.morph), atol=1e-12):
                ent = self.entities[k]
                if getattr(ent, "base_link", None) is not None and ent.base_link.is_fixed:
                    raise NotBatchable(f"{self.task_name}: fixed entity {k} moves with the seed; pass the seed in "
                                       "layout_seeds")

    def _varying(self, seeds):
        ref = self.records[0]
        recs = list(self.records)
        for s in seeds[self.B:]:
            recs.append(self._dry_build_records(s))
        out = set()
        for records in recs:
            if len(records) != len(ref) or any(_morph_key(a) != _morph_key(b) for a, b in zip(records, ref)):
                raise NotBatchable(f"{self.task_name}: the entities a seed builds differ between seeds")
            for k, (a, b) in enumerate(zip(records, ref)):
                if a.kind == "rod":
                    la, ka = _rod_rest_signature(a.rest)
                    lb, kb = _rod_rest_signature(b.rest)
                    if np.abs(la - lb).max() > 1e-9 or np.abs(ka - kb).max() > 1e-6:
                        raise NotBatchable(f"{self.task_name}: rod rest shape depends on the seed (rod rest state "
                                           "is shared by all envs)")
                elif not np.allclose(_rigid_pose(a.morph), _rigid_pose(b.morph), atol=1e-12):
                    out.add(k)
        return out

    def _dry_build_records(self, seed):
        records: list[_Record] = []
        self.new_task().build(SceneView(self, 0, self.settings, records), np.random.default_rng(seed))
        return records

    def _build_scene(self, varying):
        self.varying = varying
        self.records_template = self.records[0]
        orig = gs.options.VisOptions
        gs.options.VisOptions = lambda **kw: orig(**kw, split_envs=True)
        try:
            scene = GenesisScene(self.settings, self.rig, {}, self.cam_size, False, backdrop=self.backdrop,
                                 wooden=self.render)
        finally:
            gs.options.VisOptions = orig
        self.scene = scene
        self.entities = []
        for k, rec in enumerate(self.records_template):
            if rec.kind == "rod":
                self.entities.append(scene.gs.sim.rod_solver.add_rod(**rec.kwargs))
                continue
            args, kwargs = list(rec.args), dict(rec.kwargs)
            morph = rec.morph.model_copy(deep=True)
            if k in varying and "batch_fixed_verts" in type(morph).model_fields:
                morph = morph.model_copy(update={"batch_fixed_verts": True})
            if args:
                args[0] = morph
            else:
                kwargs["morph"] = morph
            self.entities.append(scene.gs.add_entity(*args, **kwargs))
        sizes = camera_sizes(self.cam_poses, self.cam_size, self.video_size)
        for i in range(self.B):
            for key, res in sizes.items():
                self.cameras[i][key] = scene.gs.add_camera(**genesis_camera(self.cam_poses[key.split("/")[0]], res),
                                                           env_idx=i)
        if self.nyx is not None:
            scene.cam_poses, scene.nyx = self.cam_poses, self.nyx
            self.traced = add_traced(scene, sizes)
        scene.gs.build(n_envs=self.B)
        scene.add_backdrop()
        scene.bind_arms()
        for cams in self.cameras:
            scene.attach_cameras(cams, self.cam_poses)
        self.template_poses = {}
        for k, rec in enumerate(self.records_template):
            ent = self.entities[k]
            if rec.kind == "entity" and hasattr(ent, "base_link"):
                self.template_poses[k] = transform(wxyz_to_mat(to_np(ent.get_quat(envs_idx=[0]))[0]),
                                                   to_np(ent.get_pos(envs_idx=[0]))[0])
            elif rec.kind == "entity":
                self.template_poses[k] = to_np(ent.get_particles_pos(envs_idx=[0]))[0]
        self.refresh_q()
        for v in self.views:
            v._attach()

    def _lay_out(self, i):
        """Move env i's entities from the template layout (env 0's) to its task's layout."""
        ref = self.records_template
        for k, (rec, r0) in enumerate(zip(self.records[i], ref)):
            ent = self.entities[k]
            if rec.kind == "rod":
                ent.set_pos(rec.verts[None], envs_idx=[i])
                continue
            Tm = _rigid_pose(rec.morph) @ np.linalg.inv(_rigid_pose(r0.morph))
            if np.allclose(Tm, np.eye(4), atol=1e-12):
                continue
            if hasattr(ent, "base_link"):
                T = Tm @ self.template_poses[k]
                ent.set_pos(T[:3, 3][None], envs_idx=[i], zero_velocity=True)
                ent.set_quat(mat_to_wxyz(T[:3, :3])[None], envs_idx=[i], zero_velocity=True)
            else:
                p0 = self.template_poses[k]
                p = p0 @ Tm[:3, :3].T + Tm[:3, 3]
                ent.set_particles_pos(p[None], envs_idx=[i])
                ent.set_particles_vel(np.zeros_like(p)[None], envs_idx=[i])

    def refresh_q(self, i=None):
        """Cache each arm's measured joints and velocities: ``q_cache[j][i]`` is arm j of env i."""
        ents = [a.entity for a in self.scene.arms]
        if i is None:
            self.q_cache = [to_np(f.get_dofs_position()).reshape(self.B, -1).astype(np.float64) for f in ents]
            self.dq_cache = [to_np(f.get_dofs_velocity()).reshape(self.B, -1).astype(np.float64) for f in ents]
        else:
            for j, f in enumerate(ents):
                self.q_cache[j][i] = to_np(f.get_dofs_position(envs_idx=[i]))[0]
                self.dq_cache[j][i] = to_np(f.get_dofs_velocity(envs_idx=[i]))[0]

    def on_env_call(self, i, real, name, args, kwargs):
        if name == "attach_to_link":
            self.attachments[i].append((real, args[1] if len(args) > 1 else kwargs.get("verts_ids")))
        elif name == "set_vertex_constraints":
            self.constrained[i].add(real)

    def prepare(self, i, seed):
        """Lay env i out for ``seed`` (re-using the build when it was built with that seed) and put the robot at the
        task's initial pose; returns one InitialRobot per arm."""
        return self.call(lambda: self._prepare(i, seed))

    def _prepare(self, i, seed):
        if self.fresh[i] is None or seed is None or self.fresh[i] != seed:
            for l1, l2 in self.welds[i]:
                self.scene.gs.sim.rigid_solver.delete_weld_constraint(l1, l2, envs_idx=[i])
            for rod, verts in self.attachments[i]:
                rod.detach(verts, envs_idx=[i])
            for ent in self.constrained[i]:
                ent.remove_vertex_constraints(envs_idx=[i])
            self.welds[i], self.attachments[i], self.constrained[i] = [], [], set()
            self.scene.gs.reset(self.init_state, envs_idx=[i])
            self._dry_build(i, seed, rebind=True)
            self._lay_out(i)
        self.fresh[i] = None
        view, task, rng = self.views[i], self.tasks[i], self.rngs[i]
        view.sim_time = 0.0
        self.refresh_q(i)
        inits = per_arm(task.initial_robot(view, rng))
        for arm, init in zip(view.arms, inits):
            arm.finger_hold, arm.grasp_handler = None, None
            arm.reset(init.q, init.finger)
        task.after_reset(view)
        view.hold = ([np.array(init.q, dtype=np.float64) for init in inits], [float(init.finger) for init in inits])
        return inits

    def call(self, fn):
        if threading.current_thread() is self.stepper:
            return fn()
        req = SimpleNamespace(fn=fn, out=None, exc=None, done=threading.Event())
        with self.cv:
            if self.error is not None:
                raise RuntimeError("batched scene failed") from self.error
            self.rpc.append(req)
            self.cv.notify_all()
        req.done.wait()
        if req.exc is not None:
            raise req.exc
        return req.out

    def submit(self, i, target):
        if threading.current_thread() is self.stepper:
            self.slots[i].pending = target
            self._step()
            return
        slot = self.slots[i]
        with self.cv:
            slot.pending, slot.state = target, "step"
            self.cv.notify_all()
            while slot.pending is not None and self.error is None:
                self.cv.wait()
            if self.error is not None:
                raise RuntimeError("batched scene failed") from self.error

    @contextmanager
    def io(self):
        """Mark the calling episode thread as waiting on a model server for the duration."""
        i = getattr(self.local, "slot", None)
        if i is None:
            yield
            return
        with self.cv:
            self.slots[i].state = "io"
            self.cv.notify_all()
        try:
            yield
        finally:
            with self.cv:
                self.slots[i].state = "run"

    @contextmanager
    def decision(self):
        """Like ``io`` for a model decision; with ``lockstep`` the request waits until every running episode is
        waiting for a decision, so all of them reach the model server together."""
        i = getattr(self.local, "slot", None)
        if i is None or not self.lockstep:
            with self.io():
                yield
            return
        slot = self.slots[i]
        with self.cv:
            slot.state = "decide"
            self.cv.notify_all()
            while slot.state == "decide" and self.error is None:
                self.cv.wait()
            if self.error is not None:
                raise RuntimeError("batched scene failed") from self.error
        try:
            yield
        finally:
            with self.cv:
                slot.state = "run"

    def _release_decisions(self):
        states = [s.state for s in self.slots]
        if "decide" not in states or any(st not in ("decide", "idle") for st in states):
            return False
        for s in self.slots:
            if s.state == "decide":
                s.state = "io"
        self.decision_rounds.append(states.count("decide"))
        return True

    def _can_step(self):
        states = [s.state for s in self.slots]
        if "run" in states or "step" not in states:
            return False
        return not (self.pause_while_thinking and "io" in states)

    def _step(self):
        t = time.perf_counter()
        scene = self.scene
        closing = []
        stepped = []
        for i, (v, slot) in enumerate(zip(self.views, self.slots)):
            if slot.pending is not None:
                v.hold = slot.pending
                stepped.append(i)
            closing.append(v.pre_step(*v.hold))
        for j, arm in enumerate(scene.arms):
            arm.entity.control_dofs_position(np.stack([v.arm_cmd[j] for v in self.views]), arm.motors)
            for mode in ("pos", "force"):
                idx = [i for i, v in enumerate(self.views) if v.finger_cmd[j][0] == mode]
                if not idx:
                    continue
                vals = np.stack([self.views[i].finger_cmd[j][1] for i in idx])
                if mode == "pos":
                    arm.entity.control_dofs_position(vals, arm.fingers, envs_idx=idx)
                else:
                    arm.entity.control_dofs_force(vals, arm.fingers, envs_idx=idx)
        scene.gs.step()
        self.refresh_q()
        for v, c in zip(self.views, closing):
            v.post_step(c)
        for slot in self.slots:
            if slot.env is not None and slot.env._video is not None:
                slot.env._video.on_step()
        for i in stepped:
            self.slots[i].pending = None
            if self.slots[i].state == "step":
                self.slots[i].state = "run"
        self.steps += 1
        self.step_seconds += time.perf_counter() - t

    def run(self, jobs):
        """Run each job (a callable taking an EnvView) in its own thread on whichever env is free, stepping the
        scene from this thread until all are done. Returns the jobs' results (or exceptions) in order."""
        jobs = list(jobs)
        queue = deque(enumerate(jobs))
        results: dict[int, object] = {}

        def worker(i, n, job):
            self.local.slot = i
            try:
                results[n] = job(self.envs[i])
            except BaseException as e:
                import traceback
                traceback.print_exc()
                results[n] = e
            finally:
                with self.cv:
                    self.slots[i].state = "idle"
                    self.slots[i].pending = None
                    self.cv.notify_all()

        threads = []
        with self.cv:
            try:
                while True:
                    if self.rpc:
                        req = self.rpc.popleft()
                        try:
                            req.out = req.fn()
                        except BaseException as e:
                            req.exc = e
                        req.done.set()
                        continue
                    free = [i for i, s in enumerate(self.slots) if s.state == "idle"]
                    if queue and free:
                        n, job = queue.popleft()
                        self.slots[free[0]].state = "run"
                        t = threading.Thread(target=worker, args=(free[0], n, job), daemon=True, name=f"env{free[0]}")
                        threads.append(t)
                        t.start()
                        continue
                    if not queue and len(free) == self.B:
                        break
                    if self.lockstep and self._release_decisions():
                        self.cv.notify_all()
                        continue
                    if self._can_step():
                        self._step()
                        self.cv.notify_all()
                        continue
                    self.cv.wait(0.5)
            except BaseException as e:
                self.error = e
                self.cv.notify_all()
                for req in self.rpc:
                    req.exc = RuntimeError("batched scene failed")
                    req.done.set()
                raise
        for t in threads:
            t.join(timeout=5)
        return [results.get(n) for n in range(len(jobs))]


class GpuMemSampler:
    """Peak GPU memory (MiB, as nvidia-smi reports it) of this process, sampled every ``period`` seconds."""

    def __init__(self, period=1.0):
        import os
        import subprocess
        self.peak, self._stop = 0, threading.Event()

        def run():
            while not self._stop.wait(period):
                try:
                    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                except OSError:
                    return
                for line in out.splitlines():
                    if line.count(",") != 1:
                        continue
                    pid, mib = (x.strip() for x in line.split(","))
                    if pid == str(os.getpid()):
                        self.peak = max(self.peak, int(mib))

        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        self._stop.set()
        return self.peak


def cpu_backend(task_name: str):
    """Initialise Genesis on the CPU backend with the task's precision (before any BatchCore is built)."""
    from . import scene as S
    prec = TASKS[task_name]().sim_settings().precision
    gs.init(backend=gs.cpu, precision=prec, logging_level="warning", seed=0)
    S._PRECISION = prec


def batchable(task_name: str, rig: str | None = None) -> bool:
    return make_task(task_name, rig).sim_settings().ipc is None
