"""The wood of Poly Haven's wooden_table_02 (CC0), for the table's visual meshes.

The model's plank top is cut out of its texture atlas and laid on every face of a box at the model's own scale,
tiling where a face is larger than it, with the grain along a chosen axis, so a table of any size keeps the same
planks. The rasterizer decodes base colour textures from sRGB itself, so the JPEG's pixels go in as they are, through
a cached PNG of the cut-out that renderers reading textures from files can load."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from deform_guava import CACHE

from .geometry import write_once

TEXTURE = Path(__file__).resolve().parent / "assets" / "textures" / "wooden_table_02_diff_2k.jpg"
PLANKS = (0.011, 0.641, 0.606, 0.995)
M_PER_IMAGE = 1.06 / 0.595
INSET = 6
OFFSET = 0.05


@lru_cache(maxsize=1)
def planks() -> tuple[np.ndarray, tuple[float, float]]:
    """The plank top (left, top, right, bottom in PLANKS, fractions of the atlas), less INSET pixels of its dark rim,
    and the metres its width and height span on the model."""
    from PIL import Image

    image = Image.open(TEXTURE).convert("RGB")
    w, h = image.size
    box = (np.array(PLANKS) * (w, h, w, h)).round().astype(int) + (INSET, INSET, -INSET, -INSET)
    crop = np.asarray(image.crop(tuple(box)))
    return crop, (crop.shape[1] / w * M_PER_IMAGE, crop.shape[0] / w * M_PER_IMAGE)


def mesh(boxes: list[trimesh.Trimesh], grain: int) -> trimesh.Trimesh:
    """Flat-faced meshes in one, each face mapped onto the planks from the corner of its own mesh: the grain runs
    along world axis ``grain`` on faces that contain it, and along the first in-plane axis on the others. Faces
    keep their own vertices, so their mappings do not blend; OFFSET shifts a narrow face off the seam between
    two planks."""
    _, (tu, tv) = planks()
    verts, uvs = [], []
    for box in boxes:
        v = box.vertices[box.faces].reshape(-1, 3)
        normal = np.repeat(np.abs(box.face_normals).argmax(1), 3)
        lo = box.bounds[0]
        uv = np.empty((len(v), 2))
        for a in range(3):
            plane = [i for i in range(3) if i != a]
            along = grain if grain in plane else plane[0]
            across = plane[1] if along == plane[0] else plane[0]
            sel = normal == a
            uv[sel, 0] = (v[sel, along] - lo[along]) / tu
            uv[sel, 1] = (v[sel, across] - lo[across] + OFFSET) / tv
        verts.append(v)
        uvs.append(uv)
    v = np.concatenate(verts)
    visual = trimesh.visual.TextureVisuals(uv=np.concatenate(uvs))
    return trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), visual=visual, process=False)


def texture() -> Path:
    """The plank top of ``planks`` as a PNG in the cache."""
    from PIL import Image

    crop = planks()[0]
    tag = hashlib.sha1(crop.tobytes()).hexdigest()[:16]
    path = CACHE / "textures" / f"{TEXTURE.stem}_planks_{tag}.png"
    return write_once(path, lambda tmp: Image.fromarray(crop).save(tmp))


def surface():
    import genesis as gs

    return gs.surfaces.Rough(diffuse_texture=gs.textures.ImageTexture(image_path=str(texture())), roughness=0.7)
