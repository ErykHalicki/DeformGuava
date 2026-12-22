"""Path-traced cameras through Genesis' Nyx plugin, from the ``nyx`` dependency group in its own environment.

``GenesisScene(..., nyx=Nyx())`` gives each camera ``Nyx.cameras`` names (all of them by default) a Nyx sensor beside
its rasterizer camera, so that its colour comes from the path tracer and its depth still from the rasterizer. Nyx
draws all of its cameras whenever one of them is read, so trace only the views that are needed. The scene is lit by
its backdrop HDRI alone, as an environment map projected onto a box the size of the rasterizer's backdrop sphere,
whose floor lies on z = 0 as the rasterizer's backdrop floor does. The map is scaled to light a horizontal surface
with ``IRRADIANCE``, so every panorama gives the same exposure. The plugin, a fork of gs-nyx-plugin 0.1.10 ported to
Genesis 1.5, exports rigid bodies, FEM entities (the IPC cloth), the tubes of the rods and reconstructed liquids
itself, and is imported when a scene asks for it.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from deform_guava import CACHE

from . import backdrop as B
from .camera import MountedCamera
from .geometry import write_once

DIR = CACHE / "nyx"
TONEMAPS = {"aces": "ACES_1_3", "neutral": "Neutral", "reinhard": "Reinhard"}
IRRADIANCE = 2.5
ROTATION = 0.0


@dataclass(frozen=True)
class Nyx:
    """``spp`` samples per pixel, denoised unless ``denoise`` is off, tone mapped by ``tonemap`` and exposed
    ``exposure`` stops brighter than the default; ``cameras`` names the cameras to trace, all of the scene's when
    None."""

    spp: int = 32
    denoise: bool = True
    tonemap: str = "neutral"
    exposure: float = 0.0
    cameras: tuple[str, ...] | None = None

    def __post_init__(self):
        if self.tonemap not in TONEMAPS:
            raise ValueError(f"tonemap must be one of {sorted(TONEMAPS)}, not {self.tonemap!r}")


@lru_cache(maxsize=None)
def irradiance(path: Path) -> float:
    """Luminance a linear equirectangular panorama sheds on an upward-facing surface."""
    import cv2

    hdr = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    lum = cv2.resize(hdr, (256, 128), interpolation=cv2.INTER_AREA).astype(np.float64) @ (0.0722, 0.7152, 0.2126)
    lat = (np.arange(128) + 0.5) / 128 * np.pi
    weight = np.clip(np.cos(lat) * np.sin(lat), 0.0, None) * (np.pi / 128) * (2 * np.pi / 256)
    return float(weight @ lum.sum(1))


def _environment(nps, scene):
    if scene.backdrop is None:
        raise ValueError(f"Nyx lights the scene from its backdrop HDRI, and this scene has none. {B.FETCH}")
    path = B.find(scene.backdrop.name).resolve()
    env = nps.EnvironmentMapAsset()
    env.texture, env.layout = str(path), nps.EEnvMapLayout.LongLat
    env.multiplier, env.rotation = IRRADIANCE / irradiance(path), ROTATION
    env.parallax = nps.EEnvMapParallax.Box
    half = (B.RADIUS, B.RADIUS, 0.5 * (B.RADIUS + B.EYE_HEIGHT))
    env.parallax_box_world_position = nps.float3_z_up_to_y_up_a(nps.float3(0.0, 0.0, half[2]))
    env.parallax_box_extent = nps.float3_z_up_to_y_up_a(nps.float3(*(2 * h for h in half)))
    env.parallax_box_capture_origin = nps.float3_z_up_to_y_up_a(nps.float3(0.0, 0.0, B.EYE_HEIGHT - half[2]))
    return env


def _profile(nps, fovy: float, s: Nyx) -> str:
    def write(tmp: Path):
        profile = nps.CameraProfileAsset()
        profile.set_fov_y(float(np.radians(fovy)))
        profile.colorManagement.toneMapper = getattr(nps.EToneMapper, TONEMAPS[s.tonemap])
        profile.sensor.exposure.exposureCompensation = float(s.exposure)
        nps.export_camera_profile_file(str(tmp), profile)

    return str(write_once(DIR / "profiles" / f"{s.tonemap}_ev{s.exposure:g}_fovy{fovy:g}.json", write))


def add_cameras(scene, sizes: dict[str, tuple[int, int]]) -> dict:
    """A Nyx sensor for each traced camera of a GenesisScene (``sizes`` holds every camera's resolution), added before
    the scene is built. Nyx gathers the environment from every sensor, so the first one carries it."""
    from gs_nyx import nyx_py_sdk as nps
    from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions

    s = scene.nyx
    names = set(scene.cam_poses) if s.cameras is None else set(s.cameras)
    if unknown := names - set(scene.cam_poses):
        raise KeyError(f"Nyx cameras {sorted(unknown)} are not in the scene: {sorted(scene.cam_poses)}")
    env = _environment(nps, scene)
    sensors = {}
    for key, res in sizes.items():
        if key.split("/")[0] not in names:
            continue
        cam = scene.cam_poses[key.split("/")[0]]
        kw = dict(res=tuple(res), near=getattr(cam, "near", 0.1), spp=s.spp, denoise=s.denoise,
                  camera_profile=_profile(nps, cam.fovy, s), env_maps=() if sensors else (env,))
        if isinstance(cam, MountedCamera):
            link = scene.camera_link(cam)
            kw |= dict(entity_idx=link.entity.idx, link_idx_local=link.idx_local, offset_T=cam.offset())
        else:
            kw |= dict(pos=tuple(cam.pos), lookat=tuple(cam.lookat()), up=tuple(cam.up()))
        sensors[key] = scene.gs.add_sensor(NyxCameraOptions(**kw))
    return sensors


def read(sensor, env: int = 0) -> np.ndarray:
    """The sensor's frame of env ``env`` at the current control step, HxWx3 uint8."""
    rgb = sensor.read().rgb
    return np.ascontiguousarray(rgb.reshape(-1, *rgb.shape[-3:])[env, ..., :3].cpu().numpy())

