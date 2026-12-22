"""I2RT YAM arm with the linear_4310 gripper and the wrist D405 bracket: the ``ArmModel`` and its Genesis model.

The simulated model is mujoco_menagerie's ``i2rt_yam/yam_linear_4310.xml`` (MIT, derived from I2RT's SDK), vendored
in ``assets/yam``; the kinematics read ``assets/yam/yam.urdf``, the same arm chain as a URDF. The arm faces +x in its
base frame and its six joints turn about the z axes of ``link_1`` to ``link_6``. The end-effector frame is the TCP
between the finger pads: z along the approach direction, y along the finger travel, x pointing away from the wrist
camera. The base link is a 70 x 200 mm mounting plate under the first joint's housing: its visual mesh reaches
``base_bottom`` and its collision capsule 17 mm below the base frame, so a rig stands the base
that far above what it is mounted on. The wrist cameras are a D435-like camera (640 x 480, 62.3 deg vertical field
of view) on each arm's gripper base link at the pose of the model's wrist D405, looking along the fingers.
"""
from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .arm_model import ArmModel
from .camera import mounted
from .geometry import FINGER_GAP, MESH_CACHE, write_once
from .kinematics import transform, wxyz_to_mat

ASSETS = Path(__file__).resolve().parent / "assets" / "yam"
MJCF = ASSETS / "yam_linear_4310.xml"
URDF = ASSETS / "yam.urdf"

FINGER_MAX = 0.0475
FINGER_LINKS = ("left_finger", "right_finger")
BASE_FOOTPRINT = (0.035, 0.100)
IPC_PAD_HALF = (0.0072, 0.003, 0.032)
FINGER_MASS = 0.0710042

WRIST_CAMERA_EYE = (0.0, 0.070435, 0.077006)
WRIST_CAMERA_FORWARD = (0.0, -0.422618, 0.906308)
WRIST_CAMERA_UP = (0.0, 0.906308, 0.422618)


def mjcf(ipc: bool = False) -> str:
    """The vendored model with absolute mesh paths, each finger pad's geometry on its finger body, so the two finger
    links carry everything that grasps, and the fingers stopping at closed instead of 5 mm past it, where the pads
    of an empty gripper would overlap. With ``ipc`` each finger's collision shape is one box along its pad,
    set back FINGER_GAP / 2 from the closing plane: libuipc takes one mesh per coupled link and refuses the
    overlapping boxes of the full finger, and it refuses pads that touch in the closed neutral pose. The arm's
    ``ipc_density`` gives that box the finger link's mass, so the force the coupler puts on the link is the contact
    force on the box and not that force scaled by the ratio of the two masses."""
    root = ET.parse(MJCF).getroot()
    root.find("compiler").set("meshdir", str(ASSETS / "assets"))
    root.remove(root.find("keyframe"))
    for default in root.iter("default"):
        if default.get("class") == "finger":
            default.find("joint").set("range", f"0 {FINGER_MAX}")
    pads = {f"{side}_pad" for side in ("left", "right")}
    for body in root.iter("body"):
        if body.get("name") in pads:
            body.tag = "frame"
            body.attrib.clear()
    contact = root.find("contact")
    for exclude in list(contact):
        if exclude.get("body1") in pads or exclude.get("body2") in pads:
            contact.remove(exclude)
    if ipc:
        hx, hy, hz = IPC_PAD_HALF
        for body in root.iter("body"):
            if body.get("name") not in FINGER_LINKS:
                continue
            for parent in list(body.iter()):
                for geom in list(parent.findall("geom")):
                    if geom.get("class") == "finger_body_collision":
                        parent.remove(geom)
                    elif geom.get("class") == "finger_collision":
                        z = float(geom.get("pos").split()[2]) - float(geom.get("size").split()[2]) + hz
                        geom.set("pos", f"0 {-(0.5 * FINGER_GAP + hy):.6f} {z:.6f}")
                        geom.set("size", f"{hx} {hy} {hz}")
    text = ET.tostring(root, encoding="unicode")
    path = MESH_CACHE / f"yam_linear_4310_{'ipc_' if ipc else ''}{hashlib.sha1(text.encode()).hexdigest()[:12]}.xml"
    write_once(path, lambda p: p.write_text(text))
    return str(path)


def _morph(settings, pos, quat):
    import genesis as gs

    return gs.morphs.MJCF(file=settings.robot_urdf or mjcf(settings.ipc is not None), pos=tuple(pos), quat=tuple(quat))


YAM_ARM = ArmModel(
    name="yam",
    urdf=URDF,
    base_link="arm",
    hand_link="link_6",
    finger_links=FINGER_LINKS,
    finger_max=FINGER_MAX,
    hand_to_tcp=transform(wxyz_to_mat((1.0, 0.0, 0.0, -1.0)), (0.0, 0.0, 0.1362)),
    tcp_to_eef=np.eye(3),
    down=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
    home=np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0]),
    kp=np.array([1500, 1500, 1500, 300, 300, 300, 2000, 2000], dtype=float),
    kv=np.array([60, 60, 60, 12, 12, 12, 150, 150], dtype=float),
    force=np.array([28, 28, 28, 10, 10, 10, 100, 100], dtype=float),
    morph=_morph,
    gravity_compensation=1.0,
    base_bottom=-0.010,
    finger_depth=0.004,
    finger_half_width=0.022,
    wrist_cameras={
        f"{arm}_wrist": mounted("link_6", eye=WRIST_CAMERA_EYE,
                                target=tuple(np.add(WRIST_CAMERA_EYE, WRIST_CAMERA_FORWARD)), up=WRIST_CAMERA_UP,
                                fovy=62.3, size=(640, 480), robot=arm)
        for arm in ("left", "right")
    },
    ipc_density=FINGER_MASS / (8.0 * IPC_PAD_HALF[0] * IPC_PAD_HALF[1] * IPC_PAD_HALF[2]),
)
