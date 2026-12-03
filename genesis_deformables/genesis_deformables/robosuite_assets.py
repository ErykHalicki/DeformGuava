"""guava's robosuite task modules and robosuite's object assets, made usable from Genesis.

guava's task files (guava-release/guava/sim/tasks) import robosuite at module level. ``guava_task`` executes one with
robosuite's real placement samplers (from the robosuite fork guava pins, fetched into .cache/robosuite) and inert
stand-ins for the rest of robosuite, so its constants and pure scoring functions are used as they are. ``object_mjcf``
and ``composite_mjcf`` turn robosuite objects into free-body MJCF files Genesis loads, keeping robosuite's render
convention (collision geoms hidden, visual geoms shown).
"""
from __future__ import annotations

import copy
import functools
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
GUAVA = REPO / "guava-release"
RS = REPO / ".cache" / "robosuite"
RS_URL = "https://github.com/hdacnw/robosuite.git"
RS_COMMIT = "3318cd767039a3bad0514b50f08e89e4cad1b1a7"
RS_SPARSE = ["/robosuite/*.py", "/robosuite/environments/", "/robosuite/models/objects/", "/robosuite/models/arenas/",
             "/robosuite/models/assets/arenas/", "/robosuite/models/assets/objects/*.xml",
             "/robosuite/models/assets/objects/meshes/", "/robosuite/models/assets/objects/robocasa_objects/cup_3/",
             "/robosuite/models/assets/textures/", "/robosuite/utils/"]
ASSETS = RS / "robosuite" / "models" / "assets"
OUT = REPO / ".cache" / "robosuite_genesis"
TEXTURES = {"WoodRed": "red-wood.png", "WoodGreen": "green-wood.png", "WoodDark": "dark-wood.png"}
DEFAULT_FRICTION = (1.0, 0.005, 0.0001)
_REAL = {"robosuite.utils.placement_samplers": "utils/placement_samplers.py",
         "robosuite.utils.transform_utils": "utils/transform_utils.py", "robosuite.utils.errors": "utils/errors.py"}


def fetch():
    """Sparse-clone the robosuite commit guava's third_party/robosuite submodule pins (sources, objects, textures)."""
    if (RS / ".git").exists():
        return
    RS.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--sparse", RS_URL, str(RS)], check=True)
    subprocess.run(["git", "-C", str(RS), "sparse-checkout", "set", "--no-cone", *RS_SPARSE], check=True)
    subprocess.run(["git", "-C", str(RS), "checkout", RS_COMMIT], check=True)


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name == "jit_decorator":
            return lambda f: f
        if name == "RandomizationError":
            return importlib.import_module("robosuite.utils.errors").RandomizationError
        cls = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(self, name, cls)
        return cls


class _Shim(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "robosuite" and not fullname.startswith("robosuite."):
            return None
        if fullname in _REAL:
            return importlib.util.spec_from_file_location(fullname, RS / "robosuite" / _REAL[fullname])
        return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec):
        return _Stub(spec.name)

    def exec_module(self, module):
        module.__path__ = []


@contextmanager
def robosuite_shim():
    """robosuite for the duration of the block: the real package if installed, else the shim (removed afterwards)."""
    if importlib.util.find_spec("robosuite") is not None:
        yield
        return
    fetch()
    shim = _Shim()
    sys.meta_path.insert(0, shim)
    try:
        yield
    finally:
        sys.meta_path.remove(shim)
        for k in [k for k in sys.modules if k == "robosuite" or k.startswith("robosuite.")]:
            del sys.modules[k]


@functools.cache
def guava_task(name: str):
    """guava-release/guava/sim/tasks/<name>.py as a module."""
    with robosuite_shim():
        spec = importlib.util.spec_from_file_location(f"_guava_sim_task_{name}", GUAVA / "guava/sim/tasks" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@functools.cache
def guava_config(name: str) -> dict:
    return yaml.safe_load((GUAVA / "configs" / f"{name}.yaml").read_text())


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
        sites = {s.get("name"): np.array(s.get("pos").split(), dtype=float)
                 for s in ET.parse(ASSETS / "objects" / rel).getroot().iter("site")}
        return cls(name, sites["bottom_site"], sites["top_site"], float(np.linalg.norm(sites["horizontal_radius_site"][:2])))


def place(objects, randomize: dict, reference_pos, rng: np.random.Generator, sampler=None) -> dict:
    """Sample placements with guava's make_placement_sampler (robosuite UniformRandomSampler) on rng."""
    with robosuite_shim():
        if sampler is None:
            from guava.sim.randomization import make_placement_sampler
            sampler = make_placement_sampler(objects=objects, cfg=SimpleNamespace(**randomize),
                                             reference_pos=np.asarray(reference_pos, dtype=float))
        else:
            sampler = sampler()
        for s in getattr(sampler, "samplers", {}).values():
            s.rng = rng
        sampler.rng = rng
        return sampler.sample()


def _write(tag: str, root: ET.Element) -> str:
    text = ET.tostring(root, encoding="unicode")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{tag}_{hashlib.sha1(text.encode()).hexdigest()[:16]}.xml"
    if not path.exists():
        path.write_text(text)
    return str(path)


def _group(geom, defaults) -> str | None:
    if geom.get("group") is not None:
        return geom.get("group")
    return defaults.get(geom.get("class"), {}).get("group")


def object_mjcf(rel: str, name: str, duplicate_collision_geoms: bool = True) -> str:
    """A robosuite object XML (relative to models/assets/objects) as a free body. Collision geoms (group 0) go to group
    3 so Genesis does not draw them; with duplicate_collision_geoms they get a massless visual copy that keeps the
    material, as robosuite's MujocoXMLObject does. Region geoms and sites are dropped."""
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
