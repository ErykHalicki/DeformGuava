"""Robot rigs: which arms stand where, the table they work at and the cameras that frame them.

A task names its rig (``Task.rig``) and the scene, the env and the scripted demos read the arms, the table and the
cameras from it, so a task moves between rigs by changing that name (``make_genesis_env(task, rig=...)``). Tasks
place their objects with ``Rig.table_point`` / ``table_bounds`` / ``reachable`` instead of one robot's constants.

``franka`` is the single Panda of guava's robosuite layout: table top at z = 0.8, the base (robosuite's
``fixed_mount0_base``) at (-0.56, 0, 0.922) facing +x. ``bimanual_yam`` is two I2RT YAM arms in RoboDojo's
dual-arm layout (its ``dual_x5`` rig), built by ``bimanual_rig`` from numbers in the rig frame: x forward, y left,
z up, origin on the table top midway between the arm bases. World coordinates are that frame raised to the table
top. A new station is another ``bimanual_rig`` (or ``Rig``) call: arm model, base spacing and inset, table size and
height, risers and cameras are its arguments.

An arm whose base stands on the table gets a riser plate (``Riser``): the plate sinks ``Riser.sink`` into the table
and the base plate ``Riser.embed`` into the plate, so no two faces are coplanar.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import yam as Y
from .arm_model import ArmModel
from .camera import ROBOSUITE_CAMERAS, CameraPose, MountedCamera, look_at
from .franka import FRANKA_ARM
from .yam import YAM_ARM


@dataclass(frozen=True)
class Riser:
    """A plate under an arm base standing on the table: half extents along the base's x and y, the height of its top
    above the table, how deep its underside sinks into the table and how deep the base plate sinks into it."""

    half: tuple[float, float]
    height: float
    sink: float = 0.004
    embed: float = 0.001

    def base_height(self, model: ArmModel) -> float:
        """Height of the arm's base frame above the table top."""
        return self.height - self.embed - model.base_bottom


@dataclass(frozen=True)
class ArmSpec:
    """One arm of a rig. ``model`` is its robot (``ArmModel``), ``reach`` the horizontal distance
    from the base axis within which the arm grasps at table height with the rig's grasp tilt, ``pedestal`` the radius
    of the column drawn under a base that stands off the table, ``riser`` the plate under a base on the table."""

    name: str
    model: ArmModel
    base_pos: tuple[float, float, float]
    base_yaw: float = 0.0
    home: tuple[float, ...] | None = None
    reach: tuple[float, float] = (0.0, np.inf)
    pedestal: float | None = None
    riser: Riser | None = None

    def base(self) -> np.ndarray:
        c, s = np.cos(self.base_yaw), np.sin(self.base_yaw)
        T = np.eye(4)
        T[:2, :2] = [[c, -s], [s, c]]
        T[:3, 3] = self.base_pos
        return T

    def base_quat(self) -> tuple[float, float, float, float]:
        return (float(np.cos(self.base_yaw / 2)), 0.0, 0.0, float(np.sin(self.base_yaw / 2)))

    def home_joints(self) -> np.ndarray:
        return np.array(self.model.home if self.home is None else self.home, dtype=np.float64)


@dataclass(frozen=True)
class Rig:
    """Arms, table and cameras of a robot station. ``workspace_center`` is where a task's main object goes,
    ``grasp_tilt`` how far the rig leans its grippers off vertical for a table-top grasp, ``video_camera`` the view
    that frames the station and ``cameras`` every other view by name: fixed ``CameraPose``s and ``MountedCamera``s
    whose ``robot`` names the arm that carries them."""

    name: str
    arms: tuple[ArmSpec, ...]
    table_top_z: float
    table_half: tuple[float, float, float]
    table_center: tuple[float, float] = (0.0, 0.0)
    workspace_center: tuple[float, float] = (0.0, 0.0)
    grasp_tilt: float = 0.0
    video_camera: CameraPose | None = None
    cameras: dict[str, CameraPose | MountedCamera] = field(default_factory=dict)

    def arm_index(self, key: int | str | None) -> int:
        if key is None:
            return 0
        if isinstance(key, str):
            return [a.name for a in self.arms].index(key)
        return int(key)

    def table_point(self, xy=None, dz: float = 0.0) -> np.ndarray:
        """World point ``dz`` above the table top at ``xy`` (the workspace centre by default)."""
        x, y = self.workspace_center if xy is None else xy
        return np.array([x, y, self.table_top_z + dz])

    def table_bounds(self, margin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        c, h = np.array(self.table_center), np.array(self.table_half[:2]) - margin
        return c - h, c + h

    def spare_reach(self, points, arm: int | str) -> float:
        """The least reach [m] the arm has to spare over the table points ``points`` (one point, or a sequence of
        them; xy or xyz): negative when one of them is out of its ``reach``."""
        a = self.arms[self.arm_index(arm)]
        xy = np.array([np.asarray(p, dtype=float)[:2] for p in ([points] if np.ndim(points[0]) == 0 else points)])
        r = np.linalg.norm(xy - np.asarray(a.base_pos[:2]), axis=1)
        return float(np.min(np.minimum(r - a.reach[0], a.reach[1] - r)))

    def reachable(self, xy, arm: int | str, margin: float = 0.0) -> bool:
        return self.spare_reach(xy, arm) >= margin

    def arm_for(self, points) -> int:
        """The arm with the most reach to spare over every one of the table points ``points``."""
        return int(np.argmax([self.spare_reach(points, i) for i in range(len(self.arms))]))

    def nearest_arm(self, xy) -> int:
        return int(np.argmin([np.linalg.norm(np.asarray(xy, dtype=float)[:2] - a.base_pos[:2]) for a in self.arms]))


def bimanual_rig(name: str, model: ArmModel, *, span: float, table_size: tuple[float, float], table_top_z: float,
                 base_inset: float, riser: Riser | None, home, mirror, reach: tuple[float, float],
                 workspace_x: float, grasp_tilt: float = 0.0, views: dict[str, tuple] | None = None,
                 video: tuple | None = None, wrist: dict[str, MountedCamera] | None = None,
                 table_thickness: float = 0.05) -> Rig:
    """Two arms of ``model`` facing +x, ``span`` apart, ``base_inset`` in from the near edge of a ``table_size``
    (depth along x, width along y) table whose top is ``table_top_z`` above the floor. ``home`` is the left arm's
    home joints and ``mirror`` the per-joint signs that give the right arm's. ``views`` and ``video`` are
    ``(eye, target, fovy)`` or ``(eye, target, fovy, (width, height))`` in the rig frame; ``wrist`` is the arm
    model's mounted cameras, by name."""

    def world(p):
        return np.asarray(p, float) + [0.0, 0.0, table_top_z]

    z = table_top_z + (riser.base_height(model) if riser is not None else 0.0)
    home = np.asarray(home, float)
    arms = (ArmSpec("left", model, (0.0, span / 2, z), home=tuple(map(float, home)), reach=reach, riser=riser),
            ArmSpec("right", model, (0.0, -span / 2, z), home=tuple(map(float, home * np.asarray(mirror, float))),
                    reach=reach, riser=riser))
    depth, width = table_size
    cams = {k: look_at(world(v[0]), world(v[1]), v[2], size=v[3] if len(v) > 3 else None)
            for k, v in (views or {}).items()}
    return Rig(name, arms, table_top_z=table_top_z, table_half=(depth / 2, width / 2, table_thickness / 2),
               table_center=(depth / 2 - base_inset, 0.0), workspace_center=(workspace_x, 0.0), grasp_tilt=grasp_tilt,
               video_camera=None if video is None else look_at(world(video[0]), world(video[1]), video[2]),
               cameras={**cams, **(wrist or {})})


FRANKA = Rig("franka", (ArmSpec("arm", FRANKA_ARM, (-0.56, 0.0, 0.922), reach=(0.24, 0.72), pedestal=0.09),),
             table_top_z=0.8, table_half=(0.4, 0.4, 0.025),
             video_camera=look_at((0.72, 0.0, 1.30), (0.0, 0.0, 0.83), 50),
             cameras={**ROBOSUITE_CAMERAS, **FRANKA_ARM.wrist_cameras})

YAM_HOME = (-0.399, 1.035, 1.035, -1.248, -0.133, -0.378)
YAM_MIRROR = (-1.0, 1.0, 1.0, 1.0, -1.0, -1.0)
BIMANUAL_YAM = bimanual_rig(
    "bimanual_yam", YAM_ARM, span=0.60, table_size=(1.1, 1.4), table_top_z=0.765, base_inset=0.15,
    riser=Riser((Y.BASE_FOOTPRINT[0] + 0.010, Y.BASE_FOOTPRINT[1] + 0.010), 0.011),
    home=YAM_HOME, mirror=YAM_MIRROR, reach=(0.08, 0.52), workspace_x=0.23, grasp_tilt=np.deg2rad(20.0),
    views={"head": ((0.04, 0.0, 0.543), (0.54, 0.0, -0.323), 71.0, (640, 480)),
           "frontview": ((1.60, 0.0, 0.65), (0.23, 0.0, 0.0), 45.0)},
    video=((1.33, -0.40, 0.78), (0.23, 0.0, 0.10), 44.0),
    wrist=YAM_ARM.wrist_cameras,
)

RIGS = {r.name: r for r in (FRANKA, BIMANUAL_YAM)}
