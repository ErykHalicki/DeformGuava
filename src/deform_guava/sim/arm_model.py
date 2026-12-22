"""``ArmModel``: everything the scene, the env and the scripted demos need to know about one robot arm.

An arm is a serial chain read from its URDF (``kinematics.Chain``) from the base link to the hand link, a gripper of
two fingers whose joints are each finger's opening in metres (0 closed, ``finger_max`` open), and the frames the
code plans in: the TCP between the finger pads (``hand_to_tcp``) and the end-effector frame (``tcp_to_eef``), the
TCP with the axes guava's tools expect. Poses here are in the arm's base frame; ``scene.Arm`` moves them to the
world. ``morph(settings, pos, quat)`` builds the Genesis entity's morph: the simulated model may be another file
than the URDF (the YAM's MJCF), with the same joints in the same order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .camera import MountedCamera
from .kinematics import Chain, axis_angle, transform


@dataclass(frozen=True, eq=False)
class ArmModel:
    """``down`` is the end-effector rotation of a top-down grasp at yaw 0, base frame; its fingers travel along base
    x. ``kp``, ``kv`` and ``force`` are the PD gains and force limits of the joints followed by the two fingers.
    ``base_bottom`` is how far the base plate reaches below the base frame. ``finger_depth`` is how far each finger's
    body reaches out past its pad along the finger travel, so open fingers sweep ``opening + finger_depth`` either
    side of the TCP; ``finger_half_width`` is how far they reach either side of it across that travel, up to
    3 cm above the TCP. ``ipc_density`` and ``ipc_finger_gains`` replace the link density and the finger gains when the
    IPC coupler holds the fingers."""

    name: str
    urdf: Path
    base_link: str
    hand_link: str
    finger_links: tuple[str, str]
    finger_max: float
    hand_to_tcp: np.ndarray
    tcp_to_eef: np.ndarray
    down: np.ndarray
    home: np.ndarray
    kp: np.ndarray
    kv: np.ndarray
    force: np.ndarray
    morph: Callable
    tcp_link: str | None = None
    gravity_compensation: float = 0.0
    base_bottom: float = 0.0
    finger_depth: float = 0.0
    finger_half_width: float = 0.0
    wrist_cameras: dict[str, MountedCamera] = field(default_factory=dict)
    ipc_density: float | None = None
    ipc_finger_gains: tuple[float, float, float] | None = None
    chain: Chain = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "chain", Chain(self.urdf, self.hand_link, self.base_link,
                                                tool=self.hand_to_tcp @ transform(self.tcp_to_eef)))

    @property
    def n(self) -> int:
        return self.chain.n

    @property
    def lower(self) -> np.ndarray:
        return self.chain.lower

    @property
    def upper(self) -> np.ndarray:
        return self.chain.upper

    def eef_pose(self, q) -> np.ndarray:
        return self.chain.forward(q)

    def tcp_pose(self, q) -> np.ndarray:
        return self.chain.forward(q) @ transform(self.tcp_to_eef.T)

    def ik(self, pos, R, q0, iters: int = 200, tol: float = 1e-4, restarts: int = 16) -> np.ndarray:
        """Joints putting the end-effector at ``pos`` with rotation ``R`` (base frame), from ``q0``: the closest the
        arm gets when the pose is out of reach (``Chain.closest``)."""
        return self.chain.closest(pos, R, q0, iters, tol, restarts)[0]

    def down_rotation(self, yaw: float = 0.0, tilt: float = 0.0) -> np.ndarray:
        """End-effector rotation (base frame) for a top-down grasp whose fingers travel along (cos yaw, sin yaw, 0).
        ``tilt`` leans the approach off vertical about the finger travel axis, towards (sin yaw, -cos yaw, 0), which
        keeps both fingertips level."""
        return axis_angle((0.0, 0.0, 1.0), yaw) @ self.down @ axis_angle(self.down.T @ (1.0, 0.0, 0.0), -tilt)
