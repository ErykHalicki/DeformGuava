"""HDRI backdrops: interior panoramas drawn around the rendered scene.

Genesis' rasterizer has no environment map, so a panorama is tone mapped to 8 bits and drawn twice: glowing on a
sphere around the point it was shot from, and as the colour of a floor disc on z=0, each floor texel where its ray
meets the ground, so the table stands on the photographed floor and casts shadows on it. The scene's lights are
fitted to the panorama: a directional key from where it is brightest and an ambient term, together lighting a
horizontal surface at the level the photograph shows it. ``choose`` deals one of ``HDRIS`` per seed. The .hdr files
are downloaded into .cache/assets/hdri by scripts/fetch_assets.py, and their tone-mapped textures are cached in
.cache/hdri; scenes built without rendering touch none of this.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from deform_guava import CACHE

from .geometry import write_once

HDRIS = ("photo_studio_loft_hall", "MR_INT-001_NaturalStudio_NAD", "MR_INT-003_Kitchen_Pierre",
         "MR_INT-004_BigWindowTree_Thea", "MR_INT-005_WhiteNeons_NAD", "MR_INT-006_LoftIndustrialWindow_Griffintown")
SOURCE = CACHE / "assets/hdri"
FETCH = "Download the HDRIs with scripts/fetch_assets.py."
DIR = CACHE / "hdri"
RADIUS = 6.0
EYE_HEIGHT = 1.5
MEDIAN = 0.5
MIN_ELEVATION = math.radians(40.0)
AMBIENT = (0.55, 0.3)
LOBE = 16
SINGLE = 0.35
DIFFUSE = 0.96 * 0.96 / math.pi


@dataclass(frozen=True)
class Backdrop:
    name: str
    texture: Path
    key_dir: tuple[float, float, float]
    key_color: tuple[float, float, float]
    key_intensity: float
    ambient: tuple[float, float, float]
    background: tuple[float, float, float]


def choose(backdrop: str | None, seed: int | None) -> str | None:
    """``"auto"`` deals HDRIS[seed % len(HDRIS)], or keeps the plain room with a warning if it is not in SOURCE; the
    start of a file name in SOURCE (``MR_INT-004``) or a path to an equirectangular .hdr file pins that panorama;
    None or ``"none"`` keeps the plain room."""
    if backdrop == "auto":
        name = HDRIS[(seed or 0) % len(HDRIS)]
        if any(SOURCE.glob(f"{name}*.hdr")):
            return name
        warn_missing()
        return None
    return None if backdrop == "none" else backdrop


@lru_cache(maxsize=1)
def warn_missing():
    warnings.warn(f"No HDRIs in {SOURCE}, so scenes render in the plain room. {FETCH}", stacklevel=3)


def find(name: str) -> Path:
    """A path to a .hdr file, or the one .hdr in SOURCE whose name starts with ``name``."""
    path = Path(name)
    if path.suffix == ".hdr" or path.exists():
        if not path.is_file():
            raise FileNotFoundError(f"No HDRI at {path}. {FETCH}")
        return path
    found = sorted(SOURCE.glob(f"{name}*.hdr"))
    if not found:
        raise FileNotFoundError(f"No HDRI in {SOURCE} starts with {name!r}. {FETCH}")
    if len(found) > 1:
        raise ValueError(f"{len(found)} HDRIs in {SOURCE} start with {name!r}: {[f.name for f in found]}")
    return found[0]


def directions(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """World direction of a panorama texel at polar angle ``lat`` from straight up and longitude ``lon``, the centre
    column of the image facing -x and longitude running clockwise seen from above."""
    lat, lon = np.broadcast_arrays(lat, lon)
    return np.stack([np.sin(lat) * np.cos(lon), np.sin(lat) * np.sin(lon), np.cos(lat)], -1)


def uvs(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return np.stack([0.5 - lon / (2 * np.pi), 1 - lat / np.pi], -1)


def fit_lights(hdr: np.ndarray) -> dict:
    """A key light and an ambient term for a linear RGB panorama. The key shines from the direction in the upper
    hemisphere that gathers the most light within a LOBE-powered cosine around it (the largest window, a row of
    lamps), raised to at least MIN_ELEVATION so that shadows stay short. The larger that lobe's part of all the light
    from above, the smaller the ambient share (AMBIENT, from an even sky to a single source). Colours are half
    desaturated and scaled so that key and ambient add up to white on a horizontal rough surface, which then renders
    at its own colour: DIFFUSE is the rasterizer's diffuse response to a directional light of unit intensity at
    normal incidence."""
    import cv2

    small = cv2.resize(hdr, (128, 64), interpolation=cv2.INTER_AREA).astype(np.float64)
    lat, lon = (np.arange(64) + 0.5) / 64 * np.pi, (0.5 - (np.arange(128) + 0.5) / 128) * 2 * np.pi
    d = directions(lat[:, None], lon[None, :])[:32].reshape(-1, 3)
    rgb = (np.sin(lat)[:, None, None] * small)[:32].reshape(-1, 3)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    lobes = np.clip(d @ d.T, 0.0, 1.0) ** LOBE
    gathered = lobes @ lum
    best = int(np.argmax(gathered))
    even = 1 / (LOBE + 1)
    single = (gathered[best] / lum.sum() - even) / (1 - even)
    share = AMBIENT[0] + (AMBIENT[1] - AMBIENT[0]) * min(1.0, single / SINGLE)
    elev = max(np.arcsin(d[best, 2]), MIN_ELEVATION)
    az = np.arctan2(d[best, 1], d[best, 0])
    to_light = np.array([np.cos(elev) * np.cos(az), np.cos(elev) * np.sin(az), np.sin(elev)])

    def tint(c):
        return 0.5 + 0.5 * c / c.max()

    key, ambient = tint(lobes[best] @ rgb), tint(rgb.sum(0))
    white = share * ambient + (1 - share) * key
    key, ambient = key / white, share * ambient / white
    return {
        "key_dir": (-to_light).tolist(),
        "key_color": (key / key.max()).tolist(),
        "key_intensity": float((1 - share) * key.max() / (DIFFUSE * to_light[2])),
        "ambient": ambient.tolist(),
    }


@lru_cache(maxsize=None)
def load(name: str) -> Backdrop:
    """The tone-mapped panorama and fitted lights of an HDRI, both cached beside it under the settings they were made
    with. The exposure puts the panorama's median on MEDIAN after Reinhard tone mapping and a 2.2 gamma."""
    source = find(name)
    tag = hashlib.sha1(repr((MEDIAN, MIN_ELEVATION, AMBIENT, LOBE, SINGLE)).encode()).hexdigest()[:8]
    texture = DIR / f"{source.stem}_{tag}.jpg"
    lights = texture.with_suffix(".json")

    def render(tmp: Path):
        import cv2

        hdr = cv2.cvtColor(cv2.imread(str(source), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mid = MEDIAN**2.2
        hdr = hdr * (mid / (1 - mid) / float(np.median(hdr.mean(-1))))
        ldr = np.clip(255 * (hdr / (1 + hdr)) ** (1 / 2.2), 0, 255).astype(np.uint8)
        fit = fit_lights(hdr)
        fit["background"] = (ldr.reshape(-1, 3).mean(0) / 255).tolist()
        write_once(lights, lambda t: t.write_text(json.dumps(fit)))
        cv2.imwrite(str(tmp), cv2.cvtColor(ldr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

    write_once(texture, render)
    return Backdrop(name, texture, **{k: tuple(v) if isinstance(v, list) else v
                                      for k, v in json.loads(lights.read_text()).items()})


def _grid(verts: np.ndarray, uv: np.ndarray):
    import trimesh

    rows, cols = verts.shape[:2]
    i = np.arange((rows - 1) * cols).reshape(rows - 1, cols)[:, :-1].ravel()
    faces = np.concatenate([np.stack([i, i + 1, i + cols], -1), np.stack([i + 1, i + cols + 1, i + cols], -1)])
    return trimesh.Trimesh(verts.reshape(-1, 3), faces, visual=trimesh.visual.TextureVisuals(uv=uv.reshape(-1, 2)),
                           process=False)


def sphere(radius: float = RADIUS, eye_height: float = EYE_HEIGHT):
    """The panorama on a sphere around the point it was shot from, faces towards the centre."""
    lat, lon = np.meshgrid(np.linspace(0.0, np.pi, 65), np.linspace(-np.pi, np.pi, 129), indexing="ij")
    return _grid(radius * directions(lat, lon) + (0.0, 0.0, eye_height), uvs(lat, lon))


def floor(radius: float = RADIUS, eye_height: float = EYE_HEIGHT):
    """The part of the panorama below the horizon laid on z=0 out to where the sphere meets the ground: a floor texel
    lies where its ray from the eye point meets the ground. Rings are 10 cm apart near the centre, where the mapping
    bends most, and spread out towards the edge."""
    edge = math.sqrt(radius**2 - eye_height**2)
    r, lon = np.meshgrid(np.concatenate([np.linspace(0.0, 2.0, 21), np.geomspace(2.0, edge, 16)[1:]])[::-1],
                         np.linspace(-np.pi, np.pi, 129), indexing="ij")
    verts = np.stack([r * np.cos(lon), r * np.sin(lon), np.zeros_like(r)], -1)
    return _grid(verts, uvs(np.pi - np.arctan2(r, eye_height), lon))


def nodes(backdrop: Backdrop) -> list:
    """Rasterizer meshes of the backdrop, to add to a built scene's render context. Both are marked as floors, which
    the rasterizer counts by their centre alone when it sizes its shadow maps: sized to a 12 m sphere, shadows on the
    table would lose their detail."""
    from genesis.ext import pyrender
    from PIL import Image

    texture = pyrender.Texture(source=np.asarray(Image.open(backdrop.texture).convert("RGB")), source_channels="RGB")
    glow = pyrender.MetallicRoughnessMaterial(baseColorFactor=(0.0, 0.0, 0.0, 1.0), metallicFactor=0.0,
                                              roughnessFactor=1.0, emissiveFactor=(1.0, 1.0, 1.0),
                                              emissiveTexture=texture, doubleSided=True)
    ground = pyrender.MetallicRoughnessMaterial(baseColorTexture=texture, metallicFactor=0.0, roughnessFactor=1.0)
    return [pyrender.Mesh.from_trimesh(sphere(), material=glow, smooth=True, double_sided=True, is_floor=True),
            pyrender.Mesh.from_trimesh(floor(), material=ground, smooth=True, is_floor=True)]
