"""guava's rigid robosuite tasks on Genesis: cube_stack_reverse, shell_game and can_in_bin.

Instructions, object aliases, objects, sizes, placement zones, randomization and success criteria are guava's
(its configs/<task>.yaml and sim/tasks/<task>.py); objects are robosuite's own assets, placed with robosuite's samplers.
Only scene construction and state access (contacts, poses, the grasp test) are rewritten for Genesis. Placements
are relative to the rig's workspace centre on its table top (``origin``), which on the Franka rig is robosuite's
table centre, so the tasks also run on other rigs.
"""
from __future__ import annotations

import numpy as np

import genesis as gs

from .. import robosuite_assets as RA
from ..kinematics import wxyz_to_mat
from ..scene import GenesisScene, SimSettings, to_np
from .base import Task, goal_reward, result



class GuavaRigidTask(Task):
    """A guava robosuite task rebuilt from robosuite objects. ``aliases`` maps guava's prompt names to sim names and
    ``randomize`` is guava's sim.randomize placement block."""

    aliases: dict[str, str] = {}
    randomize: dict = {}
    video_view = ((0.72, 0.0, 0.50), (0.0, 0.0, 0.03), 50.0)

    def place_origin(self, scene: GenesisScene) -> np.ndarray:
        self.origin = scene.rig.table_point()
        return self.origin

    def sim_settings(self):
        return SimSettings(substep_dt=2.5e-3, robot_coupled=False,
                           rigid={"enable_torsional_friction": True, "noslip_iterations": 10})

    def object_names(self) -> dict[str, str]:
        """guava's sim.object_aliases, sim name -> prompt name."""
        return {sim: prompt for prompt, sim in self.aliases.items()}

    def _add(self, scene: GenesisScene, name: str, path: str, pos, quat=(1.0, 0.0, 0.0, 0.0)):
        ent = scene.gs.add_entity(gs.morphs.MJCF(file=path, pos=tuple(map(float, pos)), quat=tuple(map(float, quat))),
                                  material=gs.materials.Rigid(needs_coup=False))
        scene.handles.entities[name] = ent
        scene.handles.positions[name] = lambda e=ent: to_np(e.get_pos()).reshape(-1)[:3].copy()
        return ent

    @staticmethod
    def pose(ent) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = wxyz_to_mat(to_np(ent.get_quat()).reshape(-1)[:4])
        T[:3, 3] = to_np(ent.get_pos()).reshape(-1)[:3]
        return T

    @staticmethod
    def contact_links(ent, other) -> set[tuple[int, int]]:
        """(link of ent, link of other) pairs in contact after the last step."""
        c = ent.get_contacts(with_entity=other)
        if c is None or len(c["link_a"]) == 0:
            return set()
        a, b = to_np(c["link_a"]).reshape(-1), to_np(c["link_b"]).reshape(-1)
        own = set(range(ent.link_start, ent.link_end))
        return {(int(x), int(y)) if int(x) in own else (int(y), int(x)) for x, y in zip(a, b)}

    def check_contact(self, ent, other) -> bool:
        """robosuite's check_contact: any contact between the two bodies."""
        return bool(self.contact_links(ent, other))

    def check_grasp(self, scene, ent) -> bool:
        """robosuite's _check_grasp: both fingers of one arm touch the object."""
        for arm in scene.arms:
            touched = {b for _, b in self.contact_links(ent, arm.entity)}
            if arm.left_finger.idx in touched and arm.right_finger.idx in touched:
                return True
        return False


class CubeStackReverse(GuavaRigidTask):
    """guava cube_stack_reverse (robosuite Stack with the roles swapped): put the green cube (cubeB) on the red one
    (cubeA). Success is guava's StackReverse.score: cubeB 4 cm above the table, not grasped, touching cubeA."""

    name = "genesis_cube_stack_reverse"
    instruction = "Place the green cube on top of the red cube."
    aliases = {"red cube": "cubeA", "green cube": "cubeB"}
    randomize = {"x_range": [-0.18, 0.18], "y_range": [-0.12, 0.12], "rotation": True}
    CUBE_A_HALF, CUBE_B_HALF = 0.025, 0.022

    def build(self, scene, rng):
        cubes = [RA.Placeable.box("cubeA", [self.CUBE_A_HALF] * 3), RA.Placeable.box("cubeB", [self.CUBE_B_HALF] * 3)]
        placed = RA.place(cubes, self.randomize, self.place_origin(scene), rng)
        for name, half, tex in (("cubeA", self.CUBE_A_HALF, "WoodRed"), ("cubeB", self.CUBE_B_HALF, "WoodGreen")):
            path = RA.composite_mjcf(name, [((0, 0, 0), (1, 0, 0, 0), (half, half, half))], tex, density=1000.0)
            pos, quat, _ = placed[name]
            setattr(self, name, self._add(scene, name, path, pos, quat))

    def distance(self, scene):
        a, b = self.pose(self.cubeA)[:3, 3], self.pose(self.cubeB)[:3, 3]
        return float(np.linalg.norm(b - a - [0.0, 0.0, self.CUBE_A_HALF + self.CUBE_B_HALF]))

    def score(self, scene):
        height = self.pose(self.cubeB)[2, 3]
        checks = {"lifted": height > self.origin[2] + 0.04, "released": not self.check_grasp(scene, self.cubeB),
                  "contact": self.check_contact(self.cubeB, self.cubeA)}
        xy = np.linalg.norm(self.pose(self.cubeB)[:2, 3] - self.pose(self.cubeA)[:2, 3])
        return result(checks, {"cubeB_height": float(height - self.origin[2]), "xy_offset": float(xy),
                               "finger_opening": scene.arms[0].finger_opening(),
                               "goal_reward": goal_reward(self.distance(scene))})


class ShellGame(GuavaRigidTask):
    """guava shell_game: three identical upside-down robocasa cup_3 cups in three x zones, one hiding a 3 cm red cube.
    Success is guava's ShellGame.score: the cube grasped and more than LIFT_HEIGHT above the table. guava views it
    from robosuite's sideview camera (the cups line up in depth from the front)."""

    name = "genesis_shell_game"
    instruction = ("One of the three cups hides a red cube. Lift each cup to find the hidden cube, then pick it up and "
                   "lift it.")
    aliases = {"cup a": "cup_a", "cup b": "cup_b", "cup c": "cup_c", "red cube": "cube"}
    CUPS = ("cup_a", "cup_b", "cup_c")
    CUP_XML = "robocasa_objects/cup_3/model.xml"
    CUP_HALF_Z, CUP_RADIUS, CUBE_HALF, LIFT_HEIGHT = 0.05250, 0.04330, 0.015, 0.08
    CUP_FLIPPED_QUAT = np.array([0.0, 1.0, 0.0, 0.0])
    ZONE_RANGES = [([-0.25, -0.13], [-0.10, 0.10]), ([-0.04, 0.04], [-0.10, 0.10]), ([0.13, 0.25], [-0.10, 0.10])]
    video_view = ((0.0, 0.85, 0.52), (0.0, 0.0, 0.04), 50.0)

    def build(self, scene, rng):
        cups = [RA.Placeable(n, np.array([0, 0, -self.CUP_HALF_Z]), np.array([0, 0, self.CUP_HALF_Z]), self.CUP_RADIUS)
                for n in self.CUPS]
        origin = self.place_origin(scene)
        placed = RA.SequentialSampler([
            RA.UniformSampler([cup], x_range, y_range, rotation=0, reference_pos=tuple(origin), z_offset=0.01,
                              ensure_object_boundary_in_range=False)
            for cup, (x_range, y_range) in zip(cups, self.ZONE_RANGES)]).sample(rng)
        self.cover = self.CUPS[int(rng.integers(3))]
        self.cup_ents = {}
        for name in self.CUPS:
            xy = np.asarray(placed[name][0][:2])
            path = RA.object_mjcf(self.CUP_XML, name, duplicate_collision_geoms=False)
            self.cup_ents[name] = self._add(scene, name, path, [*xy, self.origin[2] + self.CUP_HALF_Z + 0.001],
                                            self.CUP_FLIPPED_QUAT)
        h = self.CUBE_HALF
        self.cube_start = np.array([*np.asarray(placed[self.cover][0][:2]), self.origin[2] + h + 0.001])
        path = RA.composite_mjcf("cube", [((0, 0, 0), (1, 0, 0, 0), (h, h, h))], "WoodRed", density=1000.0)
        self.cube = self._add(scene, "cube", path, self.cube_start)

    def distance(self, scene):
        return float(max(0.0, self.origin[2] + self.LIFT_HEIGHT - self.pose(self.cube)[2, 3]))

    def score(self, scene):
        z = self.pose(self.cube)[2, 3]
        checks = {"grasped": self.check_grasp(scene, self.cube), "lifted": z > self.origin[2] + self.LIFT_HEIGHT}
        cup_xy = self.pose(self.cup_ents[self.cover])[:2, 3]
        return result(checks, {"cover": self.cover, "cube_height": float(z - self.origin[2]),
                               "cover_moved": float(np.linalg.norm(cup_xy - self.cube_start[:2])),
                               "finger_opening": scene.arms[0].finger_opening(),
                               "goal_reward": goal_reward(self.distance(scene))})


class CanInBin(GuavaRigidTask):
    """guava can_in_bin: put robosuite's coke can into an open-top 15 x 15 x 7 cm robosuite Bin placed at random.
    Success is guava's can_in_bin.score_state on a snapshot of this scene (bin on the table and upright, can inside
    the bin and touching it, can released). The bin ranges are guava's module defaults: its SimConfig has no
    bin_randomize field, so the yaml's bin_randomize block never reaches the task there either."""

    name = "genesis_can_in_bin"
    instruction = "Place the can inside the box."
    aliases = {"can": "can", "box": "bin_root"}
    randomize = {"x_range": [-0.17, 0.17], "y_range": [-0.3, -0.15], "rotation": True}
    BIN_SIZE, BIN_X_RANGE, BIN_Y_RANGE = (0.15, 0.15, 0.07), (-0.10, 0.10), (0.10, 0.25)
    WALL = 0.01

    def bin_geoms(self):
        """robosuite Bin._get_geom_attrs boxes for guava's bin size (base, then the four walls)."""
        size, t = np.array(self.BIN_SIZE), self.WALL
        geoms = [((0, 0, -(size[2] - t) / 2), (1, 0, 0, 0), (np.array([size[0], size[1], t]) - [t, t, 0]) / 2)]
        xs = [0, -(size[0] - t) / 2, 0, (size[0] - t) / 2]
        ys = [-(size[1] - t) / 2, 0, (size[1] - t) / 2, 0]
        ws = [size[0], size[1], size[0], size[1]]
        for x, y, w, r in zip(xs, ys, ws, [np.pi / 2, 0, -np.pi / 2, np.pi]):
            geoms.append(((x, y, 0), (np.cos(r / 2), 0, 0, np.sin(r / 2)), (t / 2, w / 2, size[2] / 2)))
        return [(tuple(map(float, p)), tuple(map(float, q)), tuple(map(float, h))) for p, q, h in geoms]

    def build(self, scene, rng):
        origin = self.place_origin(scene)
        placed = RA.place([RA.Placeable.xml("can", "can.xml")], self.randomize, origin, rng)
        pos, quat, _ = placed["can"]
        self.can = self._add(scene, "can", RA.object_mjcf("can.xml", "can"), pos, quat)
        self.bin_start = origin + [rng.uniform(*self.BIN_X_RANGE), rng.uniform(*self.BIN_Y_RANGE), self.BIN_SIZE[2] / 2]
        path = RA.composite_mjcf("bin", self.bin_geoms(), "WoodDark", density=5000.0, texrepeat="3 3")
        self.bin = self._add(scene, "bin_root", path, self.bin_start)

    def snapshot(self, scene) -> dict:
        """guava's scoring snapshot state for names ["apple", "bin"] (guava's can_in_bin calls the can apple)."""
        ents = {"apple": self.can, "bin": self.bin}
        objects = {n: {"pos": self.pose(e)[:3, 3].tolist(), "rotation": self.pose(e)[:3, :3].tolist(),
                       "held": self.check_grasp(scene, e)} for n, e in ents.items()}
        pairs = {tuple(sorted((a, b))) for a, ea in ents.items()
                 for b, eb in [*ents.items(), ("table", scene.table)] if a != b and self.check_contact(ea, eb)}
        rig = scene.rig
        return {"objects": objects, "contacts": [list(p) for p in sorted(pairs)],
                "table_xyz": [*map(float, rig.table_center), float(rig.table_top_z)],
                "table_half_xy": [float(h) for h in rig.table_half[:2]]}

    def distance(self, scene):
        return float(np.linalg.norm(self.pose(self.can)[:3, 3] - self.pose(self.bin)[:3, 3]))

    def score(self, scene):
        s = can_in_bin_score(self.snapshot(scene))
        offset = self.pose(self.can)[:3, 3] - self.pose(self.bin)[:3, 3]
        s["metrics"].update({"can_minus_bin": offset.round(4).tolist(),
                             "finger_opening": scene.arms[0].finger_opening(),
                             "goal_reward": goal_reward(self.distance(scene))})
        return s


def can_in_bin_score(state):
    """guava can_in_bin.score_state with its scoring predicates: bin on the table and upright, can inside the bin
    (|local xy| < 5.5 cm, -3.5 cm < local z < 5.5 cm), touching it and released."""
    o = state["objects"]
    contacts = {tuple(sorted(x)) for x in state["contacts"]}
    table = np.array(state["table_xyz"])
    touch = lambda a, b: tuple(sorted((a, b))) in contacts
    bin_pos = np.array(o["bin"]["pos"])
    supported = bool(touch("bin", "table") and np.all(np.abs(bin_pos[:2] - table[:2]) < np.array(state["table_half_xy"]))
                     and bin_pos[2] > table[2] - .025)
    rot = np.array(o["bin"]["rotation"])
    local = rot.T @ (np.array(o["apple"]["pos"]) - bin_pos)
    checks = {"bin_supported": supported, "bin_upright": float(rot[2, 2]) > np.cos(np.deg2rad(30)),
              "can_inside": bool(np.all(np.abs(local[:2]) < .055) and -.035 < local[2] < .055),
              "can_contacts_bin": touch("apple", "bin"), "released": not o["apple"]["held"]}
    return result(checks, {})
