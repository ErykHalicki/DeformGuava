"""Franka Panda: the ``ArmModel`` of the Panda with its parallel gripper.

The kinematics and the Genesis model are Genesis's ``panda_bullet`` URDF. The TCP is the grasp point between the
fingertips, 0.1034 m along the hand's z axis (pybullet's ``panda_grasptarget``), with the hand's axes; the
end-effector frame is that point with robosuite's ``gripper0_right_eef`` axes (a -90 deg yaw from the hand), so
guava's ``IKPoseSolver`` and ``RobotArm`` work unchanged.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
from pathlib import Path

import numpy as np

from .arm_model import ArmModel
from .camera import mounted
from .geometry import FINGER_GAP, MESH_CACHE, write_once
from .kinematics import transform

PANDA_URDF = Path(importlib.util.find_spec("genesis").submodule_search_locations[0]) / "assets" / "urdf" / \
    "panda_bullet" / "panda.urdf"


def panda_urdf_real_fingers() -> str:
    """The Panda URDF with the fingers' placeholder inertia (0.1 kg m^2) replaced by the real values.

    The IPC soft-constraint coupling feeds back torques proportional to the link inertia, which the placeholder
    inflates ~4000x and makes the arm explode. The finger collision meshes are also moved FINGER_GAP apart so they
    do not intersect in the closed neutral pose, which libuipc refuses when rigid-rigid contact is on.
    """
    text = PANDA_URDF.read_text().replace("package://meshes/", f"{PANDA_URDF.parent}/meshes/")
    finger = ('<mass value="0.015"/>\n       <inertia ixx="2.375e-6" ixy="0" ixz="0" iyy="2.375e-6" iyz="0" '
              'izz="7.5e-7"/>')

    def patch(m):
        link = re.sub(r'<mass value="0.1"/>\s*<inertia [^>]*/>', finger, m.group(0))
        side = 1.0 if m.group(1) == "left" else -1.0
        rot = "0 0 0" if side > 0 else "0 0 3.14159265359"
        return re.sub(r'(<collision>\s*)(<origin [^>]*/>\s*)?',
                      lambda c: f'{c.group(1)}<origin rpy="{rot}" xyz="0 {side * FINGER_GAP:.5f} 0"/>\n      ', link)

    text = re.sub(r'<link name="panda_(left|right)finger">.*?</link>', patch, text, flags=re.S)
    path = MESH_CACHE / f"panda_ipc_{hashlib.sha1(text.encode()).hexdigest()[:12]}.urdf"
    write_once(path, lambda p: p.write_text(text))
    return str(path)


def _morph(settings, pos, quat):
    import genesis as gs

    file = settings.robot_urdf or (str(PANDA_URDF) if settings.ipc is None else panda_urdf_real_fingers())
    return gs.morphs.URDF(file=file, pos=tuple(pos), quat=tuple(quat), fixed=True,
                          links_to_keep=["panda_grasptarget", "panda_hand"])


FRANKA_ARM = ArmModel(
    name="franka",
    urdf=PANDA_URDF,
    base_link="panda_link0",
    hand_link="panda_hand",
    tcp_link="panda_grasptarget",
    finger_links=("panda_leftfinger", "panda_rightfinger"),
    finger_max=0.04,
    hand_to_tcp=transform(translation=(0.0, 0.0, 0.1034)),
    tcp_to_eef=np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    down=np.diag([1.0, -1.0, -1.0]),
    home=np.array([0.0, -np.pi / 36, 0.0, -np.pi / 2 - np.pi / 3, 0.0, np.pi - 0.49, np.pi / 4]),
    kp=np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 200, 200], dtype=float),
    kv=np.array([450, 450, 350, 350, 200, 200, 200, 20, 20], dtype=float),
    force=np.array([87, 87, 87, 87, 12, 12, 12, 30, 30], dtype=float),
    morph=_morph,
    gravity_compensation=1.0,
    finger_depth=0.026,
    finger_half_width=0.0105,
    wrist_cameras={"wrist": mounted("panda_hand", eye=(0.075, 0.0, 0.045), target=(0.0, 0.0, 0.145),
                                    up=(1.0, 0.0, 0.0), fovy=62.0, size=(640, 480))},
    ipc_finger_gains=(2000.0, 60.0, 70.0),
)
