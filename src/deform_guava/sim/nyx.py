"""Path-traced cameras through Genesis' Nyx plugin, from the ``nyx`` dependency group in its own environment.

``GenesisScene(..., nyx=Nyx())`` gives each camera ``Nyx.cameras`` names (all of them by default) a Nyx sensor beside
its rasterizer camera, so that its colour comes from the path tracer and its depth still from the rasterizer. Nyx
draws all of its cameras whenever one of them is read, so trace only the views that are needed. The scene is lit by
its backdrop HDRI alone, as an environment map projected onto a box the size of the rasterizer's backdrop sphere,
whose floor lies on z = 0 as the rasterizer's backdrop floor does. The map is scaled to light a horizontal surface
with ``IRRADIANCE``, so every panorama gives the same exposure. The plugin is imported when a scene asks for it.

The plugin exports rigid bodies itself. ``_patch`` maps what it does not read in Genesis 1.5 onto what it does:
``_Meshes`` stands in for its FEM solver, whose render API Genesis 1.5 dropped, as one block of world-space vertices
holding the render meshes of the FEM entities (the IPC cloth) and the tubes of the rods, which the rod solver draws as
kinematic entities; liquids get the surface reconstruction backend of their solver, which the plugin reads from their
surface; and meshes the plugin writes out from memory each get a folder, so their textures stay apart.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import torch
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

    _patch()
    s = scene.nyx
    names = set(scene.cam_poses) if s.cameras is None else set(s.cameras)
    if unknown := names - set(scene.cam_poses):
        raise KeyError(f"Nyx cameras {sorted(unknown)} are not in the scene: {sorted(scene.cam_poses)}")
    for solver in (scene.gs.sim.mpm_solver, scene.gs.sim.sph_solver):
        for entity in solver.entities:
            if entity.surface.recon_backend is None:
                entity.surface.recon_backend = solver.options.vis.recon_backend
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


def _is_tube(entity) -> bool:
    return any(rod.render_entity is entity for rod in entity.scene.sim.rod_solver.entities)


class _Meshes:
    """The FEM solver as the plugin reads it: the ``entities`` it exports as FEM entities, in scene order, their
    ``n_vverts`` render vertices and ``n_vfaces`` triangles, and ``get_state_render`` giving their (B, n_vverts, 3)
    world positions, UVs and triangles, which index the whole block."""

    def __init__(self, scene):
        from gs_nyx_plugin.nyx_scene_utils import is_exportable_entity, is_fem_entity

        self._sim = scene.sim
        self.entities = [e for e in scene.entities if is_exportable_entity(e) and is_fem_entity(e)]
        self.is_active = bool(self.entities)
        self._fem, self._tubes, faces, uvs, n = [], [], [], [], 0
        for e in self.entities:
            for g in e.vgeoms:
                if _is_tube(e):
                    self._tubes.append((n, e, g.n_vverts))
                else:
                    self._fem.append((n, torch.as_tensor(e.v_start + np.asarray(g.sim_verts_idx))))
                faces.append(np.asarray(g.vmesh.faces) + n)
                uvs.append(np.zeros((g.n_vverts, 2)) if g.vmesh.uvs is None else np.asarray(g.vmesh.uvs))
                n += g.n_vverts
        self.n_vverts = n
        self.n_vfaces = sum(len(f) for f in faces)
        self._faces = torch.as_tensor(np.concatenate(faces) if faces else np.zeros((0, 3)), dtype=torch.int32)
        self._uvs = torch.as_tensor(np.concatenate(uvs) if uvs else np.zeros((0, 2)), dtype=torch.float32)

    def get_state_render(self, _substep=None):
        n_envs = max(self._sim.n_envs, 1)
        out = torch.empty((n_envs, self.n_vverts, 3), dtype=torch.float32)
        if self._fem:
            pos = self._sim.fem_solver.get_verts_pos().reshape(n_envs, -1, 3).cpu()
            for start, idx in self._fem:
                out[:, start:start + len(idx)] = pos[:, idx]
        if self._tubes:
            self._sim.rod_solver.update_render()
            for start, entity, count in self._tubes:
                out[:, start:start + count] = entity.get_vverts().reshape(n_envs, -1, 3)[:, :count].cpu()
        return out, self._uvs, self._faces


@cache
def _patch():
    """Export rod tubes as FEM-like dynamic meshes, point the plugin's FEM path at _Meshes, and write each in-memory
    mesh into a folder of its own, so that the material and texture files it comes with keep their names."""
    from genesis.utils import misc
    from gs_nyx_plugin import nyx_renderer, nyx_scene_exporter, nyx_scene_utils

    def export_obj(self, vgeom):
        folder = Path(self._export_folder) / f"vgeom_{vgeom.idx}"
        folder.mkdir(parents=True, exist_ok=True)
        vgeom.vmesh.trimesh.export(str(folder / "mesh.obj"))
        return str(folder / "mesh.obj")

    nyx_scene_exporter.NyxSceneExporter._export_vgeom_to_obj = export_obj

    for module in (nyx_scene_exporter, nyx_scene_utils):
        for name in ("is_fem_entity", "is_dynamic_mesh_entity"):
            base = getattr(module, name)
            setattr(module, name, lambda e, base=base: _is_tube(e) or base(e))

    def qd_to_torch(value, *args, **kwargs):
        return value if isinstance(value, torch.Tensor) else misc.qd_to_torch(value, *args, **kwargs)

    nyx_renderer.qd_to_torch = qd_to_torch
    init = nyx_renderer.NyxPyRenderer.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._fem_solver = _Meshes(self._scene)

    nyx_renderer.NyxPyRenderer.__init__ = __init__
