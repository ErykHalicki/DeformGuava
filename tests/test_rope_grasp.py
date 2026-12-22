"""The pinned rope grasp holds the rope only when both finger pads have closed onto it."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("genesis")

from deform_guava.sim.scene import RodEntity, RopePinGrasp

R = 0.009


@pytest.mark.parametrize("opening, offset, pinned", [(R, 0.0, True), (0.021, 0.0, False), (0.021, 0.012, False)])
def test_pins_only_a_closed_grip(opening, offset, pinned):
    attached = []
    rope = SimpleNamespace(_real=RodEntity.__new__(RodEntity), material=SimpleNamespace(segment_radius=R),
                           attach_to_link=lambda link, ids: attached.extend(ids))
    points = np.stack([np.linspace(-0.1, 0.1, 28), np.full(28, offset), np.zeros(28)], 1)
    scene = SimpleNamespace(handles=SimpleNamespace(entities={"rope": rope}), positions=lambda _: points)
    arm = SimpleNamespace(finger_mode="force", scene=scene, hand="hand", fingers=np.array([0, 1]),
                          tcp_pose=lambda: np.eye(4), measured_q=lambda: np.full(2, opening))
    grasp = RopePinGrasp()
    grasp(arm, False)
    assert bool(attached) == bool(grasp.pinned) == pinned
