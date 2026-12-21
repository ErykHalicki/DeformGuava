"""The namespace the model's code drives: one object per arm of the rig (``arm`` on the Franka rig, ``left`` and
``right`` on the bimanual one), ``show`` and ``done``. ``prompt.namespace_doc`` documents it for the model.

Every method here becomes a sandbox handler (``<arm>.<name>``, ``show``, ``done``): the model's code runs in a
subprocess, and a call there runs the method here in the episode's thread. Anything raised comes back to the code as
a HandlerError at the call site, so every check below is also the model's error message.

Motion is joint space and planned in full before anything moves. ``move_ee`` and ``move_to`` solve their straight
legs into joint waypoints (as ``ik_line`` does) and move through them like ``move_joints``: every waypoint is checked
against the joint limits, every interpolated tick's end effector against the workspace (above the table top), and the
whole path becomes a list of ticks, one joint target per control step, eased once over its length with a cosine
profile so no joint exceeds the speed cap. ``Robot`` plays the ticks into the env: the call blocks until its arm's
ticks are played, in simulated time only, so in a batched scene the other episodes keep stepping while this one waits
on its model or its code. With ``wait=False`` a motion is queued instead and plays alongside the next blocking one (of
any arm), which is how several arms move together; every queue is played out when a call ends.

Poses are in the arm's own base frame (URDF kinematics through ``ArmModel.chain``) with the gripper frame: x along
the fingers toward their tips, y the way they close. Cameras are the renderer's: exact intrinsics and poses, metric
depth. Values handed back are plain Python (lists, dicts, floats), so the code can print them; ``camera``, ``depth``,
``points`` and ``segment``'s masks are numpy arrays, for the code to process.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from deform_guava.agent.code import draw
from deform_guava.agent.code.draw import vector3
from deform_guava.sim.camera import intrinsics, pose_cv_world
from deform_guava.sim.kinematics import MAX_JUMP, matrix_rpy, rotation_error, rpy_matrix, transform

FLIP = np.diag([1.0, -1.0, -1.0])
GRIPPER_DOWN = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
FREE_DIMS = ("x", "y", "z", "roll", "pitch", "yaw")
ROTATION_DIMS = frozenset(("roll", "pitch", "yaw"))
POSE_KEYS = frozenset(("xyz", "rpy", "approach", "closing"))
STILL_OPENING_PER_S = 0.02


@dataclass(frozen=True)
class CodeOptions:
    """Limits and motion settings of the code harness. Speeds and times are simulated (robot) time."""

    max_joint_speed_deg_s: float = 60.0
    min_move_s: float = 0.3
    settle_s: float = 0.2
    gripper_s: float = 0.8
    gripper_wait_s: float = 1.5
    max_wait_s: float = 30.0
    call_robot_s: float = 120.0
    exec_timeout_s: float = 120.0
    max_output_chars: int = 4000
    show_per_call: int = 4
    show_max_side: int = 672
    jpeg_quality: int = 90
    ik_tol_m: float = 0.01
    ik_tol_deg: float = 5.0


def plain(value):
    """numpy scalars and arrays -> Python floats, ints, bools and lists, recursively."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _ease(steps):
    """Weights 0 < w <= 1 for ``steps`` ticks of an eased cosine move, ending at 1."""
    t = np.arange(1, steps + 1)
    return 0.5 - 0.5 * np.cos(np.pi * t / steps)


def _number(value, what, lo=None, hi=None, lo_open=False):
    if isinstance(value, bool) or not isinstance(value, int | float | np.number) or not np.isfinite(value):
        raise ValueError(f"{what} must be a number, got {value!r}")
    value = float(value)
    if (lo is not None and (value <= lo if lo_open else value < lo)) or (hi is not None and value > hi):
        bounds = f"{'(' if lo_open else '['}{lo}, {hi}]"
        raise ValueError(f"{what} must be in {bounds}, got {value!r}")
    return value


def _free(free):
    """``free`` as a frozenset of FREE_DIMS: None, one name or a list of them, where "xyz" and "rpy" stand for all
    three."""
    if free is None:
        return frozenset()
    names = [free] if isinstance(free, str) else free
    if not isinstance(names, list | tuple | set | frozenset):
        raise ValueError(f'free must be a name or a list of them ({", ".join(FREE_DIMS)}, "xyz", "rpy"), got {free!r}')
    out = set()
    for name in names:
        for g in {"xyz": ("x", "y", "z"), "rpy": tuple(ROTATION_DIMS)}.get(name, (name,)):
            if g not in FREE_DIMS:
                raise ValueError(f'unknown free dimension {name!r}; they are {", ".join(FREE_DIMS)}, "xyz" and "rpy"')
            out.add(g)
    if len(out) == 6:
        raise ValueError("free cannot be every dimension")
    return frozenset(out)


def _check_pose(pose):
    """Refuse anything but a dict with "xyz" and optionally "rpy", naming any other key, so a pose like
    {"xyz": ..., "pitch": 90} is not silently read as "keep the orientation"."""
    if not isinstance(pose, dict) or "xyz" not in pose:
        raise ValueError(f'a pose is {{"xyz": [x, y, z], "rpy": [roll, pitch, yaw]}} (m, deg), got {pose!r}')
    unknown = sorted(set(pose) - POSE_KEYS)
    if unknown:
        raise ValueError(f"a pose has only 'xyz' and 'rpy', not {unknown}: give all three angles in 'rpy' and "
                         'name the ones that may change in free, e.g. {"xyz": [...], "rpy": [0, 90, 0]}, '
                         'free=["roll", "yaw"] for the fingers pointing straight down')


def _angle_deg(r0, r1):
    return float(np.degrees(np.arccos(np.clip((np.trace(r0.T @ r1) - 1) / 2, -1.0, 1.0))))


class Robot:
    """The episode's arms in the env, driven by tick lists: one (joints in rad, finger opening in m) target per arm
    and control step. ``q`` and ``finger`` are what each arm is commanded now; ``push`` queues an arm's ticks and
    ``play`` steps the env until a queue (or every queue) is empty, holding arms whose queue is. A call may play at
    most ``limit`` ticks; past that the queues are dropped and the arms hold where they are."""

    def __init__(self, env, limit_ticks: int):
        self.env = env
        self.models = [spec.model for spec in env.rig.arms]
        self.fps = int(round(env.rob.control_freq))
        self.limit = limit_ticks
        self.queues = [deque() for _ in self.models]
        self.q = [np.zeros(m.n) for m in self.models]
        self.finger = [m.finger_max for m in self.models]
        self.ticks = 0
        self.moved = False
        self.fault = None

    def sync(self):
        """Command every arm where it is measured, with empty queues (after a reset)."""
        for i, m in enumerate(self.models):
            self.q[i] = np.array(self.env.joint_positions(i), dtype=float)
            self.finger[i] = float(np.clip(self.env.gripper_qpos(i), 0.0, m.finger_max))
            self.queues[i].clear()

    def begin_call(self):
        self.ticks, self.moved = 0, False

    def planned(self, i):
        """(joints, finger) arm ``i`` is commanded to once its queue has played."""
        return self.queues[i][-1] if self.queues[i] else (self.q[i].copy(), self.finger[i])

    def push(self, i, ticks):
        self.queues[i].extend(ticks)

    def hold(self, i, n):
        self.push(i, [self.planned(i)] * n)

    def action(self):
        parts = []
        for m, q, f in zip(self.models, self.q, self.finger):
            parts += [q, [1.0 - 2.0 * f / m.finger_max]]
        return np.concatenate(parts)

    def play(self, i=None):
        while self.queues[i] if i is not None else any(self.queues):
            if self.ticks >= self.limit:
                for qu in self.queues:
                    qu.clear()
                raise ValueError(f"this call has run the robot for {self.limit / self.fps:g} s of robot time, the "
                                 "limit of one call; the arms were stopped where they were commanded")
            for k, qu in enumerate(self.queues):
                if qu:
                    self.q[k], self.finger[k] = qu.popleft()
            try:
                self.env.step(self.action())
            except Exception as e:
                self.fault = e
                raise
            self.ticks += 1
            self.moved = True


class Views:
    """The episode's cameras, rendered once per simulated instant: rgb, metric depth, K and the OpenCV camera's world
    pose."""

    def __init__(self, env, names):
        self.env, self.names = env, list(names)
        self._cache = {}
        self.fault = None

    def check(self, name):
        if name not in self.names:
            raise ValueError(f"no camera {name!r}; cameras: {self.names}")

    def frame(self, name):
        self.check(name)
        now = self.env.sim_time
        hit = self._cache.get(name)
        if hit is None or hit[0] != now:
            try:
                rgb, depth, _, T = self.env.capture_with_depth(name, arm=0)
            except Exception as e:
                self.fault = e
                raise
            hit = (now, np.ascontiguousarray(rgb, dtype=np.uint8), np.asarray(depth, dtype=np.float32).reshape(
                rgb.shape[:2]), self.K(name), self.env.base_to_world(0) @ T)
            self._cache[name] = hit
        return hit[1:]

    def pose_world(self, name):
        """OpenCV camera -> world 4x4, where the camera is now (no render)."""
        self.check(name)
        return pose_cv_world(self.env.scene.camera_pose(name))

    def K(self, name):
        """Intrinsics with pixel centres at integer coordinates (OpenCV), half a pixel from the renderer's."""
        self.check(name)
        K = intrinsics(*self.env.camera_size(name), self.env.scene.camera_pose(name).fovy)
        K[:2, 2] -= 0.5
        return K


class Arm:
    """One arm's handlers. ``i`` is its index in the rig, ``name`` the name the namespace gives it."""

    METHODS = ("joint_names", "cameras", "base_pose", "state", "limits", "velocity", "camera", "depth", "points",
               "camera_matrix", "camera_pose", "project", "pixel_to_plane", "annotate", "segment", "locate", "fk",
               "ik", "ik_line", "move_joints", "move_ee", "move_to", "set_gripper", "wait")

    def __init__(self, ns: "Namespace", i: int):
        self.ns, self.robot, self.views, self.opts = ns, ns.robot, ns.views, ns.opts
        self.i = i
        spec = ns.env.rig.arms[i]
        self.name, self.model, self.base = spec.name, spec.model, spec.base()
        self.tool = transform(self.model.down.T @ GRIPPER_DOWN)
        self.names = list(self.model.chain.joint_names)
        self.limits_deg = np.degrees(np.stack([self.model.lower, self.model.upper], axis=1))
        self.z_min = ns.env.rig.table_top_z - spec.base_pos[2]
        self.fps = self.robot.fps

    def _joints(self):
        return np.degrees(self.ns.env.joint_positions(self.i))

    def _commanded(self):
        return np.degrees(self.robot.planned(self.i)[0])

    def _opening(self):
        return float(np.clip(self.ns.env.gripper_qpos(self.i) / self.model.finger_max, 0.0, 1.0))

    def forward(self, q_deg):
        """4x4 gripper pose in the base frame for joints in degrees."""
        return self.model.chain.forward(np.radians(q_deg)) @ self.tool

    def _pose(self, q):
        T = self.forward(q)
        return {"xyz": [round(float(v), 4) for v in T[:3, 3]],
                "rpy": [round(float(v), 2) for v in np.degrees(matrix_rpy(T[:3, :3]))],
                "approach": [round(float(v), 3) + 0.0 for v in T[:3, 0]],
                "closing": [round(float(v), 3) + 0.0 for v in T[:3, 1]]}

    def joint_names(self):
        """Joint names, in the order joint vectors use."""
        return list(self.names)

    def cameras(self):
        """Camera names, for arm.camera() and show()."""
        return list(self.views.names)

    def base_pose(self):
        """4x4 pose of this arm's base frame in the world frame (z up, shared by every arm): p_world = T[:3,:3] @
        p_base + T[:3,3]."""
        return plain(np.round(self.base, 6))

    def state(self):
        """{"joints": {name: deg}, "gripper": 0..1 (0 closed, 1 open), "end_effector": pose}, as measured."""
        q = self._joints()
        return plain({"joints": {n: round(float(v), 2) for n, v in zip(self.names, q)},
                      "gripper": round(self._opening(), 3) + 0.0, "end_effector": self._pose(q)})

    def limits(self):
        """{"joints": {name: [min, max] deg}, "workspace": {"z": [min, max] m}, the heights the end effector must
        stay within (the table top is the minimum), "speed_deg_s": the joint speed of a move at speed=1, "tol": the
        default [metres, degrees] a pose must be reached within}."""
        return plain({"joints": {n: [round(float(a), 2), round(float(b), 2)] for n, (a, b) in
                                 zip(self.names, self.limits_deg)},
                      "workspace": {"z": [round(float(self.z_min), 4), round(float(self.z_min) + 1.5, 4)]},
                      "speed_deg_s": self.opts.max_joint_speed_deg_s,
                      "tol": [self.opts.ik_tol_m, self.opts.ik_tol_deg]})

    def velocity(self):
        """{name: deg/s} for the joints and "gripper": opening per second, as measured."""
        from deform_guava.sim.scene import to_np

        dq = to_np(self.ns.env.scene.arm(self.i).entity.get_dofs_velocity()).reshape(-1)
        out = {n: round(float(np.degrees(v)), 3) + 0.0 for n, v in zip(self.names, dq)}
        out["gripper"] = round(float(dq[self.model.n:].mean() / self.model.finger_max), 3) + 0.0
        return out

    def camera(self, name):
        """Current frame of camera ``name``: numpy uint8 HxWx3 in RGB order, for your code to process."""
        return self.views.frame(name)[0].copy()

    def depth(self, name):
        """Depth in metres along the camera's optical axis, float32 HxW on the same pixel grid as arm.camera(name);
        NaN where nothing is in view."""
        d = self.views.frame(name)[1].copy()
        d[~np.isfinite(d) | (d <= 0)] = np.nan
        return d

    def _T(self, name):
        """OpenCV camera -> this arm's base 4x4, where the camera is now."""
        return np.linalg.inv(self.base) @ self.views.pose_world(name)

    def points(self, name, frame="camera"):
        """3D point per pixel, float32 HxWx3 metres, on the same grid as arm.camera(name); NaN where nothing is in
        view. frame="camera" is the camera's own frame (x right, y down, z forward); frame="base" is this arm's base
        frame."""
        if frame not in ("camera", "base"):
            raise ValueError(f'frame must be "camera" or "base", got {frame!r}')
        _, _, K, T_world = self.views.frame(name)
        d = self.depth(name)
        h, w = d.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        p = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], axis=-1)
        if frame == "base":
            T = np.linalg.inv(self.base) @ T_world
            p = p @ T[:3, :3].T + T[:3, 3]
        return p.astype(np.float32)

    def camera_matrix(self, name):
        """3x3 pinhole intrinsics K, as nested lists: a camera-frame point (x, y, z) is at pixel
        u = K[0][0] * x / z + K[0][2], v = K[1][1] * y / z + K[1][2]."""
        return plain(np.round(self.views.K(name), 4))

    def camera_pose(self, name):
        """4x4 camera-to-base transform T, as nested lists: p_base = T[:3,:3] @ p_cam + T[:3,3]. Camera axes are
        x right, y down, z forward. A wrist camera's is where the wrist is now, so it changes with every move."""
        return plain(np.round(self._T(name), 6))

    def _pixels(self, name, points):
        T, K = self._T(name), self.views.K(name)
        cam = (np.asarray(points, dtype=float).reshape(-1, 3) - T[:3, 3]) @ T[:3, :3]
        front = cam[:, 2] > 1e-6
        uv = np.full((len(cam), 2), np.nan)
        uv[front] = cam[front, :2] / cam[front, 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
        return uv, front

    def project(self, name, xyz):
        """Pixel [u, v] of a base-frame point in camera ``name`` (a list of points gives a list of pixels). The pixel
        may lie outside the image; a point behind the camera raises."""
        try:
            points = np.asarray(xyz, dtype=float)
            single = points.ndim == 1
            points = points.reshape(-1, 3)
        except (TypeError, ValueError) as err:
            raise ValueError(f"xyz must be [x, y, z] or a list of them, got {xyz!r}") from err
        uv, front = self._pixels(name, points)
        if not front.all():
            raise ValueError("a point is behind the camera")
        return plain(np.round(uv[0] if single else uv, 2))

    def pixel_to_plane(self, name, u, v, z):
        """Base-frame [x, y, z] where the ray through pixel (u, v) of camera ``name`` meets the horizontal plane at
        base-frame height z. Raises if the ray never does."""
        T, K = self._T(name), self.views.K(name)
        u, v, z = _number(u, "u"), _number(v, "v"), _number(z, "z")
        ray = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        if abs(ray[2]) < 1e-9 or (z - T[2, 3]) / ray[2] <= 0:
            raise ValueError(f"the ray through pixel ({u}, {v}) does not meet the plane z = {z}")
        return plain(np.round(T[:3, 3] + (z - T[2, 3]) / ray[2] * ray, 4))

    def _segment(self, text, name):
        if self.ns.segmenter is None:
            raise ValueError("segment and locate are unavailable in this run (no SAM3 server); use the images, depth "
                             "and points")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"text must name what to find, e.g. \"red cup\", got {text!r}")
        name = self.views.names[0] if name is None else name
        rgb = self.views.frame(name)[0]
        return name, [(float(s), np.asarray(m, bool)) for s, m in self.ns.segmenter.instances(text.strip(), rgb)]

    @staticmethod
    def _box(mask):
        vs, us = np.nonzero(mask)
        return [float(us.min()), float(vs.min()), float(us.max() + 1), float(vs.max() + 1)]

    def segment(self, text, name=None):
        """Instances of what ``text`` names in camera ``name``'s current frame (default: the first camera), best
        first: [{"score", "box": [x0, y0, x1, y1] px, "mask": HxW bool array}]."""
        return [{"score": round(s, 3), "box": [round(v, 1) for v in self._box(m)], "mask": m}
                for s, m in self._segment(text, name)[1] if m.any()]

    def locate(self, text, name=None):
        """segment() as numbers: per instance, best first, {"score", "box", "center_px": the mask's centroid
        [u, v], "pixels": its area, "xyz": base-frame median of its points, "top_z": its 95th-percentile height,
        "size": [dx, dy, dz] m, the 5th-95th percentile extents}, from the mask eroded by 2 px."""
        from scipy.ndimage import binary_erosion

        name, found = self._segment(text, name)
        points = self.points(name, "base") if found else None
        out = []
        for score, mask in found:
            if not mask.any():
                continue
            vs, us = np.nonzero(mask)
            entry = {"score": round(score, 3), "box": [round(v, 1) for v in self._box(mask)],
                     "center_px": [round(float(us.mean()), 1), round(float(vs.mean()), 1)],
                     "pixels": int(len(us)), "xyz": None, "top_z": None, "size": None}
            inner = binary_erosion(mask, iterations=2)
            p = points[inner if inner.sum() >= 20 else mask]
            p = p[np.isfinite(p).all(axis=1)]
            if len(p) >= 10:
                lo, hi = np.percentile(p, [5, 95], axis=0)
                entry.update(xyz=np.round(np.median(p, axis=0), 4), top_z=round(float(hi[2]), 4),
                             size=np.round(hi - lo, 4))
            out.append(plain(entry))
        return out

    def _vector(self, q, base=None, relative=False):
        """A joint vector (list in joint order, or {name: deg}) as an absolute array. A dict may name some joints
        only: the rest keep ``base`` (absolute) or change by 0 (relative)."""
        base = self._joints() if base is None else np.asarray(base, dtype=float)
        if isinstance(q, dict):
            unknown = sorted(set(q) - set(self.names))
            if unknown:
                raise ValueError(f"unknown joints {unknown}; joints: {self.names}")
            out = np.zeros(len(self.names)) if relative else base.copy()
            for name, value in q.items():
                out[self.names.index(name)] = float(value)
        else:
            try:
                out = np.asarray(q, dtype=float).reshape(-1)
            except (TypeError, ValueError) as err:
                raise ValueError(f"a joint vector must be {len(self.names)} numbers or a {{name: deg}} dict, "
                                 f"got {q!r}") from err
            if out.shape != (len(self.names),):
                raise ValueError(f"a joint vector has {len(self.names)} entries ({self.names}), got {out.size}")
        if not np.isfinite(out).all():
            raise ValueError(f"joint vector has non-finite values: {q!r}")
        return base + out if relative else out

    def _rotation(self, pose):
        if "rpy" not in pose:
            raise ValueError("a pose needs 'rpy' (degrees) as well as 'xyz'")
        return rpy_matrix(*np.radians(vector3(pose["rpy"], "pose 'rpy'")))

    def _parse_pose(self, pose, free=frozenset()):
        _check_pose(pose)
        if "rpy" not in pose and free:
            return vector3(pose["xyz"], "pose 'xyz'"), self.forward(self._commanded())[:3, :3]
        return vector3(pose["xyz"], "pose 'xyz'"), self._rotation(pose)

    def fk(self, q=None):
        """End effector pose {"xyz": [m], "rpy": [deg], "approach", "closing"} for joint vector q (default: the
        current joints)."""
        q = self._joints() if q is None else self._vector(q)
        return plain(self._pose(q))

    def _at_limit(self, q):
        lo, hi = self.limits_deg.T
        return [n for n, v, a, b in zip(self.names, q, lo, hi) if v - a < 1.0 or b - v < 1.0]

    def _tol(self, tol):
        if tol is None:
            return self.opts.ik_tol_m, self.opts.ik_tol_deg
        try:
            m, deg = tol
            m = self.opts.ik_tol_m if m is None else float(m)
            deg = self.opts.ik_tol_deg if deg is None else float(deg)
        except (TypeError, ValueError):
            raise ValueError(f"tol must be [metres, degrees] (either may be None for the default), got {tol!r}") \
                from None
        if not (np.isfinite(m) and np.isfinite(deg) and m > 0 and deg > 0):
            raise ValueError(f"tol must be two positive numbers [metres, degrees], got {tol!r}")
        return m, deg

    def _closest(self, pos, rot, seed_deg, free, restarts, rot_weight, iters=200, tol=1e-4):
        """The joints (deg) within the limits that bring the gripper closest to ``pos`` with rotation ``rot``, the
        ``free`` dimensions unconstrained (a free roll, pitch or yaw is searched with the joints): (joints, position
        error m, orientation error rad), errors leaving the free dimensions out. Bounded least squares from the
        seed, retried from ``restarts`` seeds drawn within the limits (a fixed stream) when it misses."""
        from scipy.optimize import least_squares

        lo, hi = np.radians(self.limits_deg).T
        n = len(lo)
        keep = np.array([axis not in free for axis in "xyz"], dtype=float)
        angles = matrix_rpy(rot)
        spin = [i for i, name in enumerate(("roll", "pitch", "yaw")) if name in free]
        any_rot = len(spin) == 3
        extra = [] if any_rot else angles[spin]

        def errors(x):
            T = self.model.chain.forward(x[:n]) @ self.tool
            dp = keep * (pos - T[:3, 3])
            if any_rot:
                return dp, np.zeros(3)
            a = angles.copy()
            a[spin] = x[n:]
            return dp, rotation_error(T[:3, :3], rpy_matrix(*a))

        def residual(x):
            dp, dr = errors(x)
            return dp if any_rot else np.concatenate([dp, rot_weight * dr])

        bounds = (np.concatenate([lo, np.full(len(extra), -np.inf)]), np.concatenate([hi, np.full(len(extra), np.inf)]))
        jac = "2-point"
        if not spin:
            scale = -np.concatenate([keep, np.full(3, rot_weight)])[:, None]

            def jac(x):
                return scale * self.model.chain.jacobian(x)

        def solve(q):
            x = least_squares(residual, np.concatenate([np.clip(q, lo, hi), extra]), jac=jac, bounds=bounds,
                              method="trf", max_nfev=iters).x
            dp, dr = errors(x)
            return x[:n], float(np.linalg.norm(dp)), float(np.linalg.norm(dr))

        best = solve(np.radians(np.asarray(seed_deg, dtype=float)))
        rng = np.random.default_rng(0)
        for _ in range(restarts):
            if best[1] < tol and best[2] < 10 * tol:
                break
            q, m, r = solve(rng.uniform(lo, hi))
            if m + rot_weight * r < best[1] + rot_weight * best[2]:
                best = (q, m, r)
        return np.degrees(best[0]), best[1], best[2]

    def _solve(self, pos, rot, seed, free=frozenset(), restarts=16, tol=None):
        """(joints, residual m, residual deg, reached): the closest the arm gets to the pose from ``seed``, reached
        when within ``tol`` (metres, degrees). The solver trades position for orientation error at the tolerances'
        ratio."""
        tol_m, tol_deg = tol or (self.opts.ik_tol_m, self.opts.ik_tol_deg)
        q, res_m, res_rad = self._closest(pos, rot, seed, free, restarts, tol_m / np.radians(tol_deg))
        res_deg = float(np.degrees(res_rad))
        return q, res_m, res_deg, res_m <= tol_m and res_deg <= tol_deg

    def _grasp(self, pos, rot, seed, free=frozenset(), tol=None):
        """``rot``, or ``rot`` turned 180 deg about the fingers when only that turn of it is in reach: the two
        fingers close symmetrically, so both are the same grasp. Left as is when an angle is free."""
        if free & ROTATION_DIMS or self._solve(pos, rot, seed, free, tol=tol)[3]:
            return rot
        flipped = rot @ FLIP
        return flipped if self._solve(pos, flipped, seed, free, tol=tol)[3] else rot

    def _round(self, q):
        lo, hi = self.limits_deg.T
        return np.clip(np.round(q, 3), lo, hi)

    def _out_of_reach(self, pos, q, res_m, res_deg, free=frozenset(), tol=None):
        tol_m, tol_deg = tol or (self.opts.ik_tol_m, self.opts.ik_tol_deg)
        lo, hi = self.limits_deg.T
        limits = [f"{n} at its limit ({a if v - a < 1.0 else b:.1f})" for n, v, a, b in zip(self.names, q, lo, hi)
                  if v - a < 1.0 or b - v < 1.0]
        return (f"out of reach: the closest the arm gets to xyz {np.round(pos, 4).tolist()} at that orientation"
                f"{' (' + ', '.join(sorted(free)) + ' free)' if free else ''} is "
                f"{res_m * 100:.1f} cm and {res_deg:.1f} deg off" + (f", with {', '.join(limits)}" if limits else "")
                + f" (tolerance {tol_m * 100:.1f} cm and {tol_deg:.1f} deg; tol=[metres, degrees] changes it)")

    def ik(self, pose, seed=None, free=None, tol=None):
        """The closest the arm gets to ``pose``: {"q": [deg], "reached": bool, "residual_m", "residual_deg",
        "at_limit": [joint names within 1 deg of a limit], "flipped"}. Does not move the arm. ``seed`` (a joint
        vector) is where the search starts, default the current joints."""
        free, tol = _free(free), self._tol(tol)
        pos, rot = self._parse_pose(pose, free)
        seed = self._joints() if seed is None else self._vector(seed)
        grasp = self._grasp(pos, rot, seed, free, tol)
        q, res_m, res_deg, reached = self._solve(pos, grasp, seed, free, tol=tol)
        return plain({"q": self._round(q), "reached": reached, "residual_m": round(res_m, 5),
                      "residual_deg": round(res_deg, 2), "at_limit": self._at_limit(q), "flipped": grasp is not rot})

    def ik_line(self, start, end, n=20, free=None, tol=None):
        """n joint vectors (lists, deg) along the straight line from pose ``start`` to pose ``end``, endpoints
        included, each solved seeded from the one before (the first from the current joints). Raises if a point is
        out of reach. Does not move the arm."""
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 2:
            raise ValueError(f"n must be an integer >= 2, got {n!r}")
        free, tol = _free(free), self._tol(tol)
        seed = self._joints()
        p0, r0 = self._parse_pose(start, free)
        p1, r1 = self._parse_pose(end, free)
        r0, r1 = self._grasp(p0, r0, seed, free, tol), self._grasp(p1, r1, seed, free, tol)
        return plain(self._line(p0, r0, p1, r1, int(n), seed, free, tol))

    def _line(self, p0, r0, p1, r1, n, seed, free=frozenset(), tol=None):
        from scipy.spatial.transform import Rotation, Slerp

        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([r0, r1])))
        out = []
        for i, s in enumerate(np.linspace(0.0, 1.0, n)):
            pos = p0 + s * (p1 - p0)
            prev = seed
            seed, res_m, res_deg, reached = self._solve(pos, slerp([s]).as_matrix()[0], seed, free, restarts=0,
                                                        tol=tol)
            if not reached:
                raise ValueError(f"point {i} of {n} on the line is "
                                 f"{self._out_of_reach(pos, seed, res_m, res_deg, free, tol)}")
            jump = float(np.max(np.abs(np.asarray(seed) - np.asarray(prev))))
            if jump > np.degrees(MAX_JUMP):
                raise ValueError(f"point {i} of {n} on the line needs a joint to jump {jump:.0f} deg, to another "
                                 "configuration of the arm; go there by another path or with move_joints")
            out.append(self._round(seed))
        return out

    def _waypoints(self, q, relative):
        if isinstance(q, np.ndarray):
            q = q.tolist()
        if isinstance(q, dict) or (isinstance(q, list | tuple) and q
                                   and not isinstance(q[0], list | tuple | dict | np.ndarray)):
            many = [q]
        elif isinstance(q, list | tuple) and q:
            many = list(q)
        else:
            raise ValueError(f"move_joints takes a joint vector or a list of them, got {q!r}")
        start = self._commanded()
        out, prev = [], start
        for i, v in enumerate(many):
            try:
                target = self._vector(v, base=start if relative else prev, relative=relative)
            except ValueError as err:
                raise ValueError(f"waypoint {i}: {err}") from None
            out.append(target)
            prev = target
        return out

    def _check_limits(self, q, i):
        lo, hi = self.limits_deg.T
        bad = [f"{n}={v:.1f} (limits {a:.1f}..{b:.1f})" for n, v, a, b in zip(self.names, q, lo, hi)
               if v < a - 1e-6 or v > b + 1e-6]
        if bad:
            raise ValueError(f"waypoint {i} is outside the joint limits: {', '.join(bad)}")

    def _check_workspace(self, q, what):
        xyz = self.forward(q)[:3, 3]
        if xyz[2] < self.z_min - 1e-6:
            raise ValueError(f"{what}: the end effector would reach z={xyz[2]:.3f} m, below the table top at "
                             f"z={self.z_min:.3f} m (end effector {np.round(xyz, 3).tolist()}); nothing moved")

    def _steps(self, seconds):
        return max(1, int(round(seconds * self.fps)))

    def _run(self, ticks, wait):
        self.robot.push(self.i, ticks)
        if wait:
            self.robot.play(self.i)
        return self.state()

    def _speed(self, speed):
        return 1.0 if speed is None else _number(speed, "speed", 0.0, 1.0, lo_open=True)

    def move_joints(self, q, relative=False, speed=None, wait=True):
        """Move through one joint vector or a list of them (waypoints); returns arm.state(). With wait=False the
        motion is queued and the call returns at once."""
        speed = self._speed(speed)
        waypoints = self._waypoints(q, bool(relative))
        for i, w in enumerate(waypoints):
            self._check_limits(w, i)
        finger = self.robot.planned(self.i)[1]
        nodes = np.stack([self._commanded(), *waypoints])
        lengths = np.abs(np.diff(nodes, axis=0)).max(axis=1)
        arc = np.concatenate([[0.0], np.cumsum(lengths)])
        seconds = max(np.pi / 2 * float(arc[-1]) / (self.opts.max_joint_speed_deg_s * speed), self.opts.min_move_s)
        ticks = []
        for w in _ease(self._steps(seconds)):
            s = w * arc[-1]
            i = min(int(np.searchsorted(arc, s, side="right")) - 1, len(lengths) - 1)
            f = (s - arc[i]) / lengths[i] if lengths[i] > 0 else 1.0
            sample = nodes[i] + f * (nodes[i + 1] - nodes[i])
            self._check_workspace(sample, f"waypoint {i}")
            ticks.append((np.radians(sample), finger))
        ticks += [ticks[-1]] * int(round(self.opts.settle_s * self.fps))
        return self._run(ticks, bool(wait))

    def move_ee(self, dxyz=(0.0, 0.0, 0.0), drpy=(0.0, 0.0, 0.0), frame="gripper", speed=None, free=None, tol=None,
                wait=True):
        """Step the end effector from where it was commanded to be, in a straight line by ``dxyz`` (m) while turning
        it by ``drpy`` (deg, about the frame's x, y, z); returns arm.state(). Frame "gripper" turns with the gripper,
        frame "base" is the base frame, the turn about the end effector point."""
        if frame not in ("gripper", "base"):
            raise ValueError(f'frame must be "gripper" or "base", got {frame!r}')
        free, tol = _free(free), self._tol(tol)
        d = vector3(dxyz, "dxyz")
        turn = rpy_matrix(*np.radians(vector3(drpy, "drpy")))
        start = self._commanded()
        T = self.forward(start)
        p0, r0 = T[:3, 3], T[:3, :3]
        p1, r1 = (p0 + r0 @ d, r0 @ turn) if frame == "gripper" else (p0 + d, turn @ r0)
        r1 = self._grasp(p1, r1, start, free, tol)
        n = 1 + max(1, int(np.ceil(np.linalg.norm(d) / 0.01)), int(np.ceil(_angle_deg(r0, r1) / 5.0)))
        return self.move_joints(self._line(p0, r0, p1, r1, n, start, free, tol)[1:], speed=speed, wait=wait)

    def move_to(self, pose, path="line", approach=0.0, clearance=None, speed=None, free=None, tol=None, wait=True):
        """Move the end effector to ``pose`` in one motion; returns arm.state(). The motion is a chain of legs from
        where the arm was commanded to be: lift (with ``clearance``, straight up to that base-frame height), transit
        (to the approach start, turning to the pose's orientation), descent (with ``clearance``, straight down to the
        approach start) and approach (with ``approach`` > 0 m, the last stretch straight along the fingers)."""
        if path not in ("line", "joint"):
            raise ValueError(f'path must be "line" or "joint", got {path!r}')
        approach = _number(approach, "approach (m)", 0.0)
        if clearance is not None:
            clearance = _number(clearance, "clearance (base-frame height, m)")
        start = self._commanded()
        T = self.forward(start)
        p0, r0 = T[:3, 3], T[:3, :3]
        _check_pose(pose)
        goal = vector3(pose["xyz"], "pose 'xyz'")
        rot = r0 if pose.get("rpy") is None else self._rotation(pose)
        free, tol = _free(free), self._tol(tol)
        rot = self._grasp(goal, rot, start, free, tol)
        if free:
            q, res_m, res_deg, reached = self._solve(goal, rot, start, free, tol=tol)
            if not reached:
                raise ValueError(f"the goal is {self._out_of_reach(goal, q, res_m, res_deg, free, tol)}")
            T = self.forward(q)
            goal, rot = T[:3, 3], T[:3, :3]
        pre = goal - approach * rot[:, 0]
        legs = []
        if clearance is not None:
            if p0[2] < clearance:
                legs.append(("lift", np.array([p0[0], p0[1], clearance]), r0))
            legs.append(("transit", np.array([pre[0], pre[1], max(clearance, pre[2])]), rot))
            if pre[2] < clearance:
                legs.append(("descent", pre, rot))
        else:
            legs.append(("transit", pre, rot))
        if approach > 0:
            legs.append(("approach", goal, rot))
        waypoints, q, p, r = [], start, p0, r0
        for name, p1, r1 in legs:
            angle = _angle_deg(r, r1)
            if np.linalg.norm(p1 - p) < 1e-6 and angle < 1e-3:
                continue
            if name == "transit" and path == "joint":
                q, res_m, res_deg, reached = self._solve(p1, r1, q, free, tol=tol)
                if not reached:
                    raise ValueError(f"the transit's end is {self._out_of_reach(p1, q, res_m, res_deg, free, tol)}")
                waypoints.append(self._round(q))
            else:
                n = 1 + max(1, int(np.ceil(np.linalg.norm(p1 - p) / 0.01)), int(np.ceil(angle / 5.0)))
                try:
                    line = self._line(p, r, p1, r1, n, q, free, tol)[1:]
                except ValueError as err:
                    raise ValueError(f"the {name} leg: {err}") from None
                waypoints += line
                q = line[-1]
            p, r = p1, r1
            if free:
                T = self.forward(q)
                p, r = T[:3, 3], T[:3, :3]
        return self.move_joints(waypoints or [start], speed=speed, wait=wait)

    def set_gripper(self, opening, wait=True):
        """Open or close the gripper: 0 closed, 1 open, anything between. Blocks until the fingers have stopped
        (they stall on what they grip, or reach the opening); returns arm.state()."""
        opening = _number(opening, "opening (0 closed, 1 open)", 0.0, 1.0)
        q, start = self.robot.planned(self.i)
        goal = opening * self.model.finger_max
        ticks = [(q, float(start + w * (goal - start))) for w in _ease(self._steps(self.opts.gripper_s))]
        ticks += [ticks[-1]] * int(round(self.opts.settle_s * self.fps))
        self.robot.push(self.i, ticks)
        if not wait:
            return self.state()
        self.robot.play(self.i)
        still = 0
        for _ in range(self._steps(self.opts.gripper_wait_s)):
            speed = abs(self.ns.env.scene.arm(self.i).finger_speed()) / self.model.finger_max
            still = still + 1 if speed < STILL_OPENING_PER_S else 0
            if still >= 3:
                break
            self.robot.hold(self.i, 1)
            self.robot.play(self.i)
        return self.state()

    def wait(self, seconds):
        """Hold still for ``seconds`` of robot time (at most the harness's cap), e.g. to let something settle;
        motions other arms have queued play meanwhile. Returns arm.state()."""
        seconds = min(_number(seconds, "seconds", 0.0), self.opts.max_wait_s)
        n = int(round(seconds * self.fps))
        if n:
            self.robot.hold(self.i, n)
            self.robot.play(self.i)
        return self.state()

    def annotate(self, name, points=None, lines=None, boxes=None, masks=None, segments=None, effector=True,
                 label=None):
        """show() camera ``name``'s current frame with things drawn on it, each in its own colour: points base-frame
        [x, y, z] (crosses), lines base-frame [xyz0, xyz1] (arrows), boxes [x0, y0, x1, y1] and masks HxW bool
        arrays on the full frame's pixels, segments arm.segment()'s list. effector=True adds this arm where it is
        measured: end effector (magenta dot), approach (yellow arrow), fingertips at their opening (cyan). Counts as
        one show(). Returns {label: [u, v], or a pair for a line, None out of view} for the points, lines and the
        effector ("ee", "approach", "fingertips")."""
        image = self.views.frame(name)[0].copy()
        h, w = image.shape[:2]
        pts = draw.labelled(points, "p", 1, lambda v, k: vector3(v, f"point {k!r}"))
        lns = draw.labelled(lines, "l", 2, draw.line)
        bxs = draw.labelled(boxes, "b", 1, draw.box)
        mks = draw.labelled(masks, "m", 2, lambda v, k: draw.mask(v, k, (h, w)))
        segs = [draw.segment_item(s, i, (h, w)) for i, s in enumerate(segments or [])]
        own = self._effector_items() if effector else {}
        taken = sorted((set(pts) & set(lns)) | ((set(pts) | set(lns)) & set(own)))
        if taken:
            raise ValueError(f"labels {taken} are used twice" + (f" (the effector draws {sorted(own)})" if own else ""))
        legend, out, colours = [], {}, iter(draw.PALETTE * 1000)
        for k, (mask, box, text) in [*((k, (m, None, k)) for k, m in mks.items()), *segs]:
            colour, cname = next(colours)
            draw.draw_mask(image, mask, colour, text)
            if box is not None:
                draw.draw_box(image, box, colour, None)
            legend.append(f"{text} {cname}")
        for k, box in bxs.items():
            colour, cname = next(colours)
            draw.draw_box(image, box, colour, k)
            legend.append(f"{k} {cname}")
        items = [*((k, "line", v, next(colours)) for k, v in lns.items()),
                 *((k, "point", v, next(colours)) for k, v in pts.items()),
                 *((k, *v) for k, v in sorted(own.items(), key=lambda kv: kv[1][0] == "point"))]
        for k, kind, xyz, (colour, cname) in items:
            uv, front = self._pixels(name, xyz)
            seen = [tuple(p) if f and 0 <= p[0] < w and 0 <= p[1] < h else None for p, f in zip(uv, front)]
            px = [tuple(int(round(c)) for c in np.clip(p, -1e4, 1e4)) if f else None for p, f in zip(uv, front)]
            if kind == "point":
                if seen[0] is not None:
                    draw.draw_point(image, px[0], colour, None if k in own else k, dot=k in own)
                out[k] = seen[0]
            else:
                if px[0] is not None and px[1] is not None:
                    draw.draw_line(image, px[0], px[1], colour, None if k in own else k, arrow=k != "fingertips")
                out[k] = seen
            legend.append(f"{k} {cname}")
        missing = [k for k, v in out.items() if v is None or (isinstance(v, list) and any(p is None for p in v))]
        title = str(label) if label is not None else f"{name} annotated: " + ", ".join(legend)
        self.ns.show(image, label=title + (f"; out of view: {', '.join(missing)}" if missing else ""))
        return plain({k: None if v is None else [None if p is None else np.round(p, 1) for p in v]
                      if isinstance(v, list) else np.round(v, 1) for k, v in out.items()})

    def _effector_items(self):
        E = self.forward(self._joints())
        ee = E[:3, 3]
        half = self.ns.env.gripper_qpos(self.i) * E[:3, 1]
        return {"ee": ("point", ee, draw.EFFECTOR_COLOURS["ee"]),
                "approach": ("line", np.stack([ee, ee + 0.04 * E[:3, 0]]), draw.EFFECTOR_COLOURS["approach"]),
                "fingertips": ("line", np.stack([ee + half, ee - half]), draw.EFFECTOR_COLOURS["fingertips"])}


class Namespace:
    """Everything the model's code reaches: one ``Arm`` per arm of the env's rig, named after it, ``show`` and
    ``done``. ``begin_call`` / ``end_call`` bracket one code execution."""

    def __init__(self, env, cameras, opts: CodeOptions, segmenter=None):
        self.env, self.opts, self.segmenter = env, opts, segmenter
        self.robot = Robot(env, int(round(opts.call_robot_s * env.rob.control_freq)))
        self.views = Views(env, cameras)
        self.arms = [Arm(self, i) for i in range(len(env.rig.arms))]
        self.shown, self.finished = [], None

    @property
    def fault(self):
        """The error the env raised under a handler (the simulator failed), which the code only saw as a
        HandlerError; None while the env is fine."""
        return self.robot.fault or self.views.fault

    def handlers(self):
        out = {f"{arm.name}.{m}": getattr(arm, m) for arm in self.arms for m in Arm.METHODS}
        return {**out, "show": self.show, "done": self.done}

    def begin_episode(self):
        self.robot.sync()
        self.begin_call()

    def begin_call(self):
        self.shown, self.finished = [], None
        self.robot.begin_call()

    def end_call(self):
        """(shown images [{label, image}], (success, summary) or None, whether the robot moved) of the call just
        run, after playing out any queued motion."""
        error = None
        try:
            self.robot.play()
        except ValueError as e:
            error = str(e)
        out = (self.shown, self.finished, self.robot.moved, error)
        self.shown, self.finished = [], None
        return out

    def show(self, view, crop=None, label=None):
        """Attach an image to this call's result so you can see it: a camera name (its current frame) or any image
        array the code made. crop = [x0, y0, x1, y1] in pixels zooms in; ``label`` names it."""
        if len(self.shown) >= self.opts.show_per_call:
            raise ValueError(f"at most {self.opts.show_per_call} show() calls per code run")
        if isinstance(view, str):
            image, name = self.views.frame(view)[0], view
        else:
            image, name = draw.to_rgb(view), "image"
        h, w = image.shape[:2]
        if crop is not None:
            try:
                box = [int(round(float(c))) for c in crop]
            except (TypeError, ValueError) as err:
                raise ValueError(f"crop must be [x0, y0, x1, y1] in pixels, got {crop!r}") from err
            if len(box) != 4:
                raise ValueError(f"crop must be [x0, y0, x1, y1] in pixels, got {crop!r}")
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError(f"crop {box} is not inside the {w}x{h} image with x0 < x1, y0 < y1")
            image, crop = image[y0:y1, x0:x1], box
        name = str(label) if label is not None else name
        if crop is not None:
            name += f", crop {crop} of {w}x{h}"
        sent = draw.downscale(image, self.opts.show_max_side)
        if sent.shape[:2] != image.shape[:2]:
            name += f", scaled from {image.shape[1]}x{image.shape[0]}"
        self.shown.append({"label": name, "image": sent})
        return f"shown {name}"

    def done(self, success, summary=""):
        """End the episode when this call returns, saying whether the directive was carried out."""
        if not isinstance(success, bool | np.bool_):
            raise ValueError(f"success must be True or False, got {success!r}")
        self.finished = (bool(success), str(summary))
        return "the episode ends when this call returns"

    def camera_views(self, tag=""):
        """The current frame of every camera, downscaled to show_max_side, labelled with its name and ``tag``."""
        out = []
        for cam in self.views.names:
            full = self.views.frame(cam)[0]
            image = draw.downscale(full, self.opts.show_max_side)
            scaled = image.shape[:2] != full.shape[:2]
            h, w = full.shape[:2]
            out.append({"label": f"{cam}{tag}, scaled from {w}x{h}" if scaled else f"{cam}{tag}", "image": image})
        return out

    def status_line(self):
        """Each arm's gripper opening and end effector pose, one line per arm."""
        lines = []
        for arm in self.arms:
            s = arm.state()
            ee = s["end_effector"]
            lines.append(f"{arm.name}: gripper {s['gripper']:.2f} (0 closed, 1 open) | end effector xyz {ee['xyz']} m "
                         f"rpy {ee['rpy']} deg, approach {ee['approach']}, closing {ee['closing']}")
        return "\n".join(lines)
