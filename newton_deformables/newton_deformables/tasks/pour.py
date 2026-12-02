"""DaXBench Pour-Water / Pour-Soup: the gripper holds a cup of liquid and pours it into a bowl."""
from __future__ import annotations

import numpy as np

from .. import franka as F
from .. import geometry as G
from .. import materials as M
from ..camera import look_at
from ..scene import DeformableScene, MPMSettings
from .base import InitialRobot, Task, chamfer, daxbench_reward, result

CUP_R, CUP_H, CUP_WALL, CUP_FLOOR = 0.05, 0.075, 0.012, 0.012
BOWL_R, BOWL_H, BOWL_WALL, BOWL_FLOOR = 0.08, 0.07, 0.012, 0.012
GRIP_DEPTH = 0.02
YAW = np.pi / 2


class PourWater(Task):
    name = "newton_pour_water"
    daxbench_name = "Pour-Water"
    instruction = "Pour the water from the cup into the bowl."
    liquid = M.WATER
    fill = 0.55
    success_fraction = 0.75
    video_camera = look_at((0.55, -0.55, 1.3), (0.02, 0.05, 0.88), 42)

    def mpm_settings(self):
        return MPMSettings(voxel_size=0.008, substeps=8, max_active_cells=16384, max_iterations=40,
                           carry_residual_strain="none", warmstart_mode="auto")

    def object_names(self):
        return {"cup": "cup", "bowl": "bowl", "water": self.liquid.name}

    def _layout(self, rng):
        cup_xy = np.array([-0.08, -0.14]) + rng.uniform([-0.03, -0.03], [0.03, 0.03])
        bowl_xy = np.array([0.02, 0.10]) + rng.uniform([-0.04, -0.03], [0.04, 0.03])
        return cup_xy, bowl_xy

    def build(self, scene: DeformableScene, rng):
        cup_xy, bowl_xy = self._layout(rng)
        self.bowl_xy = bowl_xy
        self.cup_xy = cup_xy
        self.cup_z = F.TABLE_TOP_Z + 0.10
        v, t = G.cup_mesh(BOWL_R, BOWL_H, BOWL_WALL, BOWL_FLOOR)
        scene.add_static_mesh("bowl", v, t, (bowl_xy[0], bowl_xy[1], F.TABLE_TOP_Z - BOWL_FLOOR), color=(0.92, 0.92, 0.88))
        v, t = G.cup_mesh(CUP_R, CUP_H, CUP_WALL, CUP_FLOOR)
        self.cup_body = scene.add_kinematic_mesh("cup", v, t, color=(0.75, 0.25, 0.35))
        sp = 0.5 * scene.mpm.voxel_size
        r_in = CUP_R - CUP_WALL - 0.5 * sp
        z0 = self.cup_z + CUP_FLOOR + 0.5 * sp
        liquid = G.cylinder_fill(r_in, z0, z0 + self.fill * (CUP_H - CUP_FLOOR), sp, cup_xy)
        self._add_solids(scene, liquid, cup_xy, z0, r_in, sp, rng)

    def _add_solids(self, scene, liquid, cup_xy, z0, r_in, sp, rng):
        scene.add_particles(self.liquid.name, liquid, sp, self.liquid)

    def _cup_in_tcp(self) -> np.ndarray:
        """Cup pose (outer bottom centre, z up) in the TCP frame for a rim grasp."""
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = [CUP_R - 0.5 * CUP_WALL, 0.0, CUP_H - GRIP_DEPTH]
        return T

    def initial_robot(self, scene: DeformableScene, rng):
        R = F.down_rotation(YAW)
        T_cup_tcp = self._cup_in_tcp()
        R_tcp = R @ F.R_HAND_TO_EEF.T
        cup_world = np.array([self.cup_xy[0], self.cup_xy[1], self.cup_z])
        tcp_world = cup_world - R_tcp @ T_cup_tcp[:3, 3]
        q = F.ik(tcp_world - F.BASE_POS, R, F.HOME_JOINTS, iters=400)
        finger = 0.5 * CUP_WALL
        self.tcp_start = tcp_world
        return InitialRobot(q, finger, rigid_attach={self.cup_body: T_cup_tcp})

    def _in_bowl(self, p):
        d = np.linalg.norm(p[:, :2] - self.bowl_xy, axis=1)
        return (d < BOWL_R - BOWL_WALL + 0.004) & (p[:, 2] > F.TABLE_TOP_Z) & (p[:, 2] < F.TABLE_TOP_Z + BOWL_H + 0.02)

    def _goal_points(self, n, rng=None):
        rng = np.random.default_rng(0)
        r = (BOWL_R - BOWL_WALL) * np.sqrt(rng.uniform(0, 1, n))
        th = rng.uniform(0, 2 * np.pi, n)
        z = F.TABLE_TOP_Z + rng.uniform(0.002, 0.02, n)
        return np.stack([self.bowl_xy[0] + r * np.cos(th), self.bowl_xy[1] + r * np.sin(th), z], 1)

    def distance(self, scene):
        p = scene.group_positions(self.liquid.name)
        return chamfer(p[:: max(1, len(p) // 600)], self._goal_points(600))

    def score(self, scene):
        p = scene.group_positions(self.liquid.name)
        frac = float(self._in_bowl(p).mean())
        return result({"liquid_in_bowl": frac >= self.success_fraction},
                      {"liquid_fraction_in_bowl": frac, "daxbench_reward": daxbench_reward(self.distance(scene))})


class PourSoup(PourWater):
    name = "newton_pour_soup"
    daxbench_name = "Pour-Soup"
    instruction = "Pour the soup, including the tofu and carrot pieces, from the cup into the bowl."
    liquid = M.BROTH
    fill = 0.58
    success_fraction = 0.7

    def object_names(self):
        return {"cup": "cup", "bowl": "bowl", "soup": "broth", "tofu": "tofu", "carrot": "carrot"}

    def _add_solids(self, scene, liquid, cup_xy, z0, r_in, sp, rng):
        size = 0.016
        centres = []
        top = liquid[:, 2].max()
        for k in range(4):
            for _ in range(200):
                a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, r_in - 0.7 * size * 1.4)
                c = np.array([cup_xy[0] + r * np.cos(a), cup_xy[1] + r * np.sin(a),
                              rng.uniform(z0 + 0.6 * size, top - 0.2 * size)])
                if all(np.linalg.norm(c - o) > 1.5 * size for o in centres):
                    centres.append(c)
                    break
        boxes = {"tofu": [], "carrot": []}
        keep = np.ones(len(liquid), bool)
        for k, c in enumerate(centres):
            s = size if k < 2 else 0.8 * size
            pts = G.lattice(c - 0.5 * s, c + 0.5 * s, sp)
            boxes["tofu" if k < 2 else "carrot"].append(pts)
            keep &= np.any(np.abs(liquid - c) > 0.5 * s + 0.5 * sp, axis=1)
        scene.add_particles(self.liquid.name, liquid[keep], sp, self.liquid)
        scene.add_particles("tofu", np.concatenate(boxes["tofu"]), sp, M.TOFU)
        scene.add_particles("carrot", np.concatenate(boxes["carrot"]), sp, M.CARROT)

    def score(self, scene):
        base = super().score(scene)
        solids = np.concatenate([scene.group_positions("tofu"), scene.group_positions("carrot")])
        frac = float(self._in_bowl(solids).mean())
        checks = dict(base["checks"], ingredients_in_bowl=frac >= 0.9)
        return result(checks, dict(base["metrics"], ingredient_fraction_in_bowl=frac))
