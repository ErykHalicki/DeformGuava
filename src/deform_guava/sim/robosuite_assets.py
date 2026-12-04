"""robosuite's object assets and placement samplers, made usable from Genesis.

The object meshes, XMLs and textures come from the robosuite commit guava pins, sparse-fetched into .cache/robosuite.
``UniformSampler`` and ``SequentialSampler`` reproduce robosuite's UniformRandomSampler and SequentialCompositeSampler
draw for draw, so a seed gives the same placements as guava's robosuite tasks. ``object_mjcf`` and ``composite_mjcf``
turn robosuite objects into free-body MJCF files Genesis loads, keeping robosuite's render convention (collision geoms
hidden, visual geoms shown).
"""
from __future__ import annotations

import copy
import hashlib
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np
from deform_guava import REPO

from .geometry import write_once

RS = REPO / ".cache" / "robosuite"
RS_URL = "https://github.com/hdacnw/robosuite.git"
RS_COMMIT = "3318cd767039a3bad0514b50f08e89e4cad1b1a7"
RS_SPARSE = ["/robosuite/models/assets/objects/*.xml", "/robosuite/models/assets/objects/meshes/",
             "/robosuite/models/assets/objects/robocasa_objects/cup_3/", "/robosuite/models/assets/textures/"]
ASSETS = RS / "robosuite" / "models" / "assets"
OUT = REPO / ".cache" / "robosuite_genesis"
TEXTURES = {"WoodRed": "red-wood.png", "WoodGreen": "green-wood.png", "WoodDark": "dark-wood.png"}
DEFAULT_FRICTION = (1.0, 0.005, 0.0001)


def fetch():
    """Sparse-clone the robosuite commit guava pins (object assets and textures)."""
    if (RS / ".git").exists():
        return
    RS.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--sparse", RS_URL, str(RS)], check=True)
    subprocess.run(["git", "-C", str(RS), "sparse-checkout", "set", "--no-cone", *RS_SPARSE], check=True)
    subprocess.run(["git", "-C", str(RS), "checkout", RS_COMMIT], check=True)


@dataclass
class Placeable:
    """What robosuite's placement samplers read from a MujocoObject."""

    name: str
    bottom_offset: np.ndarray
    top_offset: np.ndarray
    horizontal_radius: float

    @classmethod
    def box(cls, name, half):
        half = np.asarray(half, dtype=float)
        return cls(name, np.array([0, 0, -half[2]]), np.array([0, 0, half[2]]), float(np.linalg.norm(half[:2])))

    @classmethod
    def xml(cls, name, rel):
        """robosuite MujocoXMLObject offsets: the bottom, top and horizontal_radius sites of the object XML."""
        fetch()
        sites = {s.get("name"): np.array(s.get("pos").split(), dtype=float)
                 for s in ET.parse(ASSETS / "objects" / rel).getroot().iter("site")}
        return cls(name, sites["bottom_site"], sites["top_site"], float(np.linalg.norm(sites["horizontal_radius_site"][:2])))


@dataclass
class UniformSampler:
    """robosuite's UniformRandomSampler (on_top placement, z rotation, no fixtures)."""

    objects: list[Placeable]
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    rotation: float | tuple[float, float] | None = None
    reference_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    z_offset: float = 0.0
    ensure_object_boundary_in_range: bool = True
    ensure_valid_placement: bool = True

    def _sample_axis(self, rng, bounds, radius):
        low, high = bounds
        if self.ensure_object_boundary_in_range:
            low, high = low + radius, high - radius
        return rng.uniform(high=high, low=low)

    def _sample_quat(self, rng):
        if self.rotation is None:
            angle = rng.uniform(high=2 * np.pi, low=0)
        elif isinstance(self.rotation, (tuple, list)):
            angle = rng.uniform(high=max(self.rotation), low=min(self.rotation))
        else:
            angle = self.rotation
        return np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])

    def sample(self, rng: np.random.Generator, placed: dict | None = None) -> dict:
        placed = dict(placed or {})
        base = self.reference_pos
        for obj in self.objects:
            assert obj.name not in placed, f"Object {obj.name!r} has already been sampled"
            r, bottom = obj.horizontal_radius, obj.bottom_offset
            for _ in range(5000):
                x = self._sample_axis(rng, self.x_range, r) + base[0]
                y = self._sample_axis(rng, self.y_range, r) + base[1]
                z = self.z_offset + base[2] - bottom[-1]
                valid = not self.ensure_valid_placement or not any(
                    np.linalg.norm((x - ox, y - oy)) <= other.horizontal_radius + r
                    and z - oz <= other.top_offset[-1] - bottom[-1]
                    for (ox, oy, oz), _, other in placed.values())
                if valid:
                    placed[obj.name] = ((x, y, z), self._sample_quat(rng), obj)
                    break
            else:
                raise RuntimeError("Cannot place all objects")
        return placed


@dataclass
class SequentialSampler:
    """robosuite's SequentialCompositeSampler: each sampler places its objects around those already placed."""

    samplers: list[UniformSampler] = field(default_factory=list)

    def sample(self, rng: np.random.Generator) -> dict:
        placed = {}
        for s in self.samplers:
            placed = s.sample(rng, placed)
        return placed


def place(objects, randomize: dict, reference_pos, rng: np.random.Generator) -> dict:
    """guava's make_placement_sampler: objects uniform in randomize's x/y ranges, random yaw if randomize rotation."""
    return UniformSampler(objects, randomize["x_range"], randomize["y_range"],
                          rotation=None if randomize.get("rotation", True) else 0,
                          reference_pos=tuple(np.asarray(reference_pos, dtype=float)), z_offset=0.01,
                          ensure_object_boundary_in_range=False).sample(rng)


def _write(tag: str, root: ET.Element) -> str:
    text = ET.tostring(root, encoding="unicode")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{tag}_{hashlib.sha1(text.encode()).hexdigest()[:16]}.xml"
    write_once(path, lambda p: p.write_text(text))
    return str(path)


def _group(geom, defaults) -> str | None:
    if geom.get("group") is not None:
        return geom.get("group")
    return defaults.get(geom.get("class"), {}).get("group")


def object_mjcf(rel: str, name: str, duplicate_collision_geoms: bool = True) -> str:
    """A robosuite object XML (relative to models/assets/objects) as a free body. Collision geoms (group 0) go to group
    3 so Genesis does not draw them; with duplicate_collision_geoms they get a massless visual copy that keeps the
    material, as robosuite's MujocoXMLObject does. Region geoms and sites are dropped."""
    fetch()
    src = ASSETS / "objects" / rel
    root = ET.parse(src).getroot()
    for el in root.iter():
        if el.tag in ("mesh", "texture") and el.get("file"):
            el.set("file", str((src.parent / el.get("file")).resolve()))
    defaults = {d.get("class"): dict(d[0].attrib) for d in root.iter("default") if d.get("class") and len(d)}
    for parent in list(root.iter()):
        for el in list(parent):
            if el.tag == "site" or (el.tag == "geom" and el.get("class") == "region"):
                parent.remove(el)
    for parent in list(root.iter()):
        for geom in [g for g in parent if g.tag == "geom"]:
            if _group(geom, defaults) not in (None, "0"):
                continue
            if duplicate_collision_geoms:
                vis = copy.deepcopy(geom)
                for k in ("density", "solimp", "solref", "friction", "condim"):
                    vis.attrib.pop(k, None)
                vis.attrib.update(contype="0", conaffinity="0", group="1", mass="1e-8")
                if vis.get("name"):
                    vis.set("name", vis.get("name") + "_visual")
                parent.append(vis)
                geom.attrib.pop("material", None)
            geom.set("group", "3")
    body = root.find("worldbody/body")
    body.set("name", f"{name}_main")
    body.insert(0, ET.Element("freejoint", name=f"{name}_joint0"))
    root.set("model", name)
    return _write(name, root)


def composite_mjcf(name: str, geoms, texture: str, density: float, rgba=(1, 1, 1, 1), friction=DEFAULT_FRICTION,
                   texrepeat="1 1") -> str:
    """A free body of boxes (pos, wxyz quat, half size) with a robosuite CustomMaterial (cube texture, specular 0.4,
    shininess 0.1), as robosuite's BoxObject / CompositeObject generate them."""
    fetch()
    root = ET.Element("mujoco", model=name)
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name=f"{name}_tex", type="cube", file=str(ASSETS / "textures" / TEXTURES[texture]))
    ET.SubElement(asset, "material", name=f"{name}_mat", texture=f"{name}_tex", texrepeat=texrepeat, specular="0.4",
                  shininess="0.1", rgba=" ".join(map(str, rgba)))
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=f"{name}_main")
    ET.SubElement(body, "freejoint", name=f"{name}_joint0")
    fr = " ".join(map(str, friction))
    for k, (pos, quat, half) in enumerate(geoms):
        common = dict(type="box", pos=" ".join(map(str, pos)), quat=" ".join(map(str, quat)),
                      size=" ".join(map(str, half)))
        ET.SubElement(body, "geom", name=f"{name}_g{k}", group="3", density=str(density), friction=fr, **common)
        ET.SubElement(body, "geom", name=f"{name}_g{k}_vis", group="1", contype="0", conaffinity="0", mass="1e-8",
                      material=f"{name}_mat", **common)
    return _write(name, root)
