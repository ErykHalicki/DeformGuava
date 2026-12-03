"""DaXBench Pour-Water / Pour-Soup: the gripper holds a cup of MPM liquid and pours it into a bowl."""
from __future__ import annotations

import numpy as np
import genesis as gs

from .. import franka as F
from .. import geometry as G
from ..camera import look_at
from ..scene import GenesisScene, SimSettings, to_np
from .base import InitialRobot, Task, chamfer, daxbench_reward, result

CUP_R, CUP_H, CUP_WALL, CUP_FLOOR = 0.05, 0.075, 0.012, 0.012
BOWL_R, BOWL_H, BOWL_WALL, BOWL_FLOOR = 0.08, 0.07, 0.012, 0.012
GRIP_DEPTH = 0.02
YAW = np.pi / 2
GRID_DENSITY = 128.0
PARTICLE = 0.01 * 64.0 / GRID_DENSITY
LIQUID_E = 1e4
CUP_SDF_CELL = 0.001
CUP_GROUP = 0x10000


class PourWater(Task):
    name = "genesis_pour_water"
    daxbench_name = "Pour-Water"
    instruction = "Pour the water from the cup into the bowl."
    liquid_name = "water"
    particles = True
    fill = 0.55
    success_fraction = 0.75
    video_camera = look_at((0.64, 0.74, 1.25), (0.0, 0.02, 0.88), 38)

    def sim_settings(self):
        pad = 3.0 / GRID_DENSITY - 3.0 / 128.0
        return SimSettings(substep_dt=1e-3, precision="32", mpm_grid_density=GRID_DENSITY, mpm_thin_walls=True,
                           particle_lower=(-0.24 - pad, -0.32 - pad, F.TABLE_TOP_Z - 0.02 - pad),
                           particle_upper=(0.24 + pad, 0.30 + pad, F.TABLE_TOP_Z + 0.42 + pad),
                           robot_coup_links=("panda_hand", "panda_leftfinger", "panda_rightfinger"))

    def surface(self):
        return gs.surfaces.Water(color=(0.55, 0.75, 0.95))

    def object_names(self):
        return {"cup": "cup", "bowl": "bowl", "water": self.liquid_name}

    def _layout(self, rng):
        cup_xy = np.array([-0.08, -0.14]) + rng.uniform([-0.03, -0.03], [0.03, 0.03])
        bowl_xy = np.array([0.02, 0.10]) + rng.uniform([-0.04, -0.03], [0.04, 0.03])
        return cup_xy, bowl_xy

    def build(self, scene: GenesisScene, rng):
        self.cup_xy, self.bowl_xy = self._layout(rng)
        self.cup_z = F.TABLE_TOP_Z + 0.10
        self._add_container(scene, "bowl", G.container_mjcf("bowl", BOWL_R, BOWL_H, BOWL_WALL, BOWL_FLOOR, free=False),
                            (self.bowl_xy[0], self.bowl_xy[1], F.TABLE_TOP_Z), (0.92, 0.92, 0.88))
        self.cup = scene.gs.add_entity(
            gs.morphs.Mesh(file=G.cached_obj(G.cup_mesh(CUP_R, CUP_H, CUP_WALL, CUP_FLOOR), "cup"),
                           pos=(self.cup_xy[0], self.cup_xy[1], self.cup_z), fixed=False, convexify=False,
                           contype=CUP_GROUP, conaffinity=CUP_GROUP),
            material=gs.materials.Rigid(rho=500.0, needs_coup=True, coup_friction=0.4, friction=0.4,
                                        sdf_cell_size=CUP_SDF_CELL, sdf_max_res=256),
            surface=gs.surfaces.Default(color=(0.75, 0.25, 0.35)),
        )
        scene.handles.entities["cup"] = self.cup
        r_in = CUP_R - CUP_WALL - 0.5 * PARTICLE
        z0 = self.cup_z + CUP_FLOOR + 0.5 * PARTICLE
        h = self.fill * (CUP_H - CUP_FLOOR)
        self.liquid = scene.gs.add_entity(
            gs.morphs.Cylinder(pos=(self.cup_xy[0], self.cup_xy[1], z0 + 0.5 * h), radius=r_in, height=h),
            material=gs.materials.MPM.Liquid(E=LIQUID_E, nu=0.2, rho=1000.0, sampler="regular"),
            surface=self.surface(),
        )
        scene.handles.entities[self.liquid_name] = self.liquid
        scene.handles.positions[self.liquid_name] = lambda: to_np(self.liquid.get_particles_pos()).reshape(-1, 3)
        self._add_solids(scene, rng, r_in, z0 + h)

    def _add_solids(self, scene, rng, r_in, top):
        pass

    def _add_container(self, scene: GenesisScene, name: str, xml: str, pos, color):
        ent = scene.gs.add_entity(gs.morphs.MJCF(file=xml, pos=tuple(pos)),
                                  material=gs.materials.Rigid(needs_coup=True, coup_friction=0.4, friction=0.4),
                                  surface=gs.surfaces.Default(color=tuple(color)))
        scene.handles.entities[name] = ent
        return ent

    def _cup_in_tcp(self) -> np.ndarray:
        """Cup pose (outer bottom centre, z up) in the TCP frame for a rim grasp."""
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = [CUP_R - 0.5 * CUP_WALL, 0.0, CUP_H - GRIP_DEPTH]
        return T

    def initial_robot(self, scene: GenesisScene, rng):
        R = F.down_rotation(YAW)
        R_tcp = R @ F.R_HAND_TO_EEF.T
        cup_world = np.array([self.cup_xy[0], self.cup_xy[1], self.cup_z])
        tcp_world = cup_world - R_tcp @ self._cup_in_tcp()[:3, 3]
        q = F.ik(tcp_world - F.BASE_POS, R, F.HOME_JOINTS, iters=400)
        return InitialRobot(q, 0.5 * CUP_WALL)

    def after_reset(self, scene: GenesisScene):
        scene.finger_hold = 0.5 * CUP_WALL
        scene.gs.sim.rigid_solver.add_weld_constraint(scene.hand.idx, self.cup.links[0].idx)

    def _in_bowl(self, p):
        d = np.linalg.norm(p[:, :2] - self.bowl_xy, axis=1)
        return (d < BOWL_R - BOWL_WALL + 0.004) & (p[:, 2] > F.TABLE_TOP_Z) & (p[:, 2] < F.TABLE_TOP_Z + BOWL_H + 0.02)

    def _goal_points(self, n):
        rng = np.random.default_rng(0)
        r = (BOWL_R - BOWL_WALL) * np.sqrt(rng.uniform(0, 1, n))
        th = rng.uniform(0, 2 * np.pi, n)
        z = F.TABLE_TOP_Z + BOWL_FLOOR + rng.uniform(0.002, 0.02, n)
        return np.stack([self.bowl_xy[0] + r * np.cos(th), self.bowl_xy[1] + r * np.sin(th), z], 1)

    def distance(self, scene):
        p = scene.positions(self.liquid_name)
        return chamfer(p[:: max(1, len(p) // 600)], self._goal_points(600))

    def score(self, scene):
        frac = float(self._in_bowl(scene.positions(self.liquid_name)).mean())
        return result({"liquid_in_bowl": frac >= self.success_fraction},
                      {"liquid_fraction_in_bowl": frac, "daxbench_reward": daxbench_reward(self.distance(scene))})


class PourSoup(PourWater):
    name = "genesis_pour_soup"
    daxbench_name = "Pour-Soup"
    instruction = "Pour the soup, including the tofu and carrot pieces, from the cup into the bowl."
    liquid_name = "broth"
    fill = 0.5
    success_fraction = 0.7

    def surface(self):
        return gs.surfaces.Glass(color=(0.85, 0.55, 0.22, 0.9), roughness=0.3)

    def object_names(self):
        return {"cup": "cup", "bowl": "bowl", "soup": "broth", "tofu": "tofu", "carrot": "carrot"}

    def _add_solids(self, scene, rng, r_in, top):
        size = 0.016
        self.solids = {"tofu": [], "carrot": []}
        centres = []
        for k in range(4):
            s = size if k < 2 else 0.8 * size
            for _ in range(200):
                a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, r_in - 0.75 * size)
                c = np.array([self.cup_xy[0] + r * np.cos(a), self.cup_xy[1] + r * np.sin(a), top + 0.6 * size + 0.02 * k])
                if all(np.linalg.norm(c[:2] - o[:2]) > 1.5 * size or abs(c[2] - o[2]) > 1.2 * size for o in centres):
                    centres.append(c)
                    break
            kind = "tofu" if k < 2 else "carrot"
            color = (0.96, 0.93, 0.80) if kind == "tofu" else (0.95, 0.45, 0.10)
            ent = scene.gs.add_entity(
                gs.morphs.Box(pos=tuple(centres[-1]), size=(s, s, s)),
                material=gs.materials.MPM.Elastic(E=6e3 if kind == "tofu" else 1.2e4, nu=0.3, rho=1050.0,
                                                  sampler="regular"),
                surface=gs.surfaces.Default(color=color, vis_mode="visual"),
            )
            scene.handles.entities[f"{kind}{k}"] = ent
            self.solids[kind].append(ent)

    def _solid_positions(self):
        return np.array([to_np(e.get_particles_pos()).reshape(-1, 3).mean(0) for v in self.solids.values() for e in v])

    def score(self, scene):
        base = super().score(scene)
        frac = float(self._in_bowl(self._solid_positions()).mean())
        checks = dict(base["checks"], ingredients_in_bowl=frac >= 0.75)
        return result(checks, dict(base["metrics"], ingredient_fraction_in_bowl=frac))
