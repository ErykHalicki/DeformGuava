"""Samplers and meshes for the deformable task scenes."""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import numpy as np
from deform_guava import CACHE
import trimesh

MESH_CACHE = CACHE / "meshes"
FINGER_GAP = 0.0009


def write_once(path: Path, write) -> Path:
    """Create a content-addressed cache file with write(tmp_path) and an atomic rename, so processes and threads that
    build the same scene at once never read a half-written file."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.stem}.{os.getpid()}.{threading.get_ident()}{path.suffix}")
        write(tmp)
        os.replace(tmp, path)
    return path


def tshirt_mask(x, y, scale=1.0):
    """T-shirt silhouette in a 1x1 box (x across shoulders, y from hem (-) to collar (+))."""
    x, y = x / scale, y / scale
    body = (np.abs(x) <= 0.25) & (y >= -0.5) & (y <= 0.35)
    sleeves = (np.abs(x) <= 0.5) & (y >= 0.1) & (y <= 0.35) & (y >= 0.1 + 0.6 * (np.abs(x) - 0.25))
    collar = (x**2 + (y - 0.38) ** 2) <= 0.1**2
    return (body | sleeves) & ~collar


def cup_mesh(radius: float, height: float, wall: float, floor: float, segments: int = 48) -> trimesh.Trimesh:
    """Watertight solid cup (annular wall + floor), origin at the outer bottom centre."""
    th = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    co, si = np.cos(th), np.sin(th)
    ri = radius - wall
    rings = [
        (radius, 0.0),
        (radius, height),
        (ri, height),
        (ri, floor),
    ]
    verts = []
    for r, z in rings:
        verts += [(r * c, r * s, z) for c, s in zip(co, si)]
    verts.append((0.0, 0.0, 0.0))
    verts.append((0.0, 0.0, floor))
    verts = np.array(verts, dtype=np.float32)
    n = segments
    tris = []

    def band(a, b):
        for k in range(n):
            k1 = (k + 1) % n
            i0, i1, j0, j1 = a * n + k, a * n + k1, b * n + k, b * n + k1
            tris.extend([(i0, i1, j0), (i1, j1, j0)])

    band(0, 1)
    band(1, 2)
    band(2, 3)
    cb, cf = 4 * n, 4 * n + 1
    for k in range(n):
        k1 = (k + 1) % n
        tris.append((cb, k1, k))
        tris.append((cf, 3 * n + k, 3 * n + k1))
    mesh = trimesh.Trimesh(verts, np.array(tris, dtype=np.int64), process=False)
    mesh.fix_normals()
    return mesh




def sheet_mesh(mask_fn, half_extent_xy, spacing):
    """Triangulated planar grid (z = 0) keeping the cells whose corners all satisfy mask_fn(x, y)."""
    xs = np.arange(-half_extent_xy[0], half_extent_xy[0] + 0.5 * spacing, spacing)
    ys = np.arange(-half_extent_xy[1], half_extent_xy[1] + 0.5 * spacing, spacing)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    inside = mask_fn(X, Y)
    idx = -np.ones(X.shape, dtype=np.int64)
    idx[inside] = np.arange(inside.sum())
    verts = np.stack([X[inside], Y[inside], np.zeros(inside.sum())], 1)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    ok = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    faces = np.concatenate([np.stack([a[ok], b[ok], c[ok]], 1), np.stack([a[ok], c[ok], d[ok]], 1)])
    used = np.unique(faces)
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[faces]


def strip_mesh(points_xy, z, width, height):
    """Thin flat boxes along consecutive 2D points (a goal marker drawn on the table)."""
    boxes = []
    for a, b in zip(points_xy[:-1], points_xy[1:]):
        ln = float(np.linalg.norm(b - a))
        if ln < 1e-9:
            continue
        box = trimesh.creation.box((ln + width, width, height))
        T = np.eye(4)
        ang = np.arctan2(b[1] - a[1], b[0] - a[0])
        T[:2, :2] = [[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]
        T[:3, 3] = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), z + 0.5 * height]
        box.apply_transform(T)
        boxes.append(box)
    return trimesh.util.concatenate(boxes)


def cached_obj(mesh: trimesh.Trimesh, tag: str) -> str:
    """Write the mesh to a content-addressed .obj file and return its path."""
    MESH_CACHE.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1(np.ascontiguousarray(mesh.vertices, np.float64).tobytes()
                     + np.ascontiguousarray(mesh.faces, np.int64).tobytes()).hexdigest()[:16]
    path = MESH_CACHE / f"{tag}_{h}.obj"
    write_once(path, mesh.export)
    return str(path)


def container_mjcf(tag: str, radius: float, height: float, wall: float, floor: float, free: bool, density: float = 500.0,
                   contype: int = 1, conaffinity: int = 1, n_seg: int = 24, pad: float = 0.0) -> str:
    """MJCF of a cup or bowl as one body: exact primitives for collision (wall boxes and a floor cylinder, which give
    particle solvers a clean signed distance) and the smooth ``cup_mesh`` drawn in their place. ``pad`` thickens the
    collision walls outward and the floor downward, out of sight, so that thin walls stay tight for the particles."""
    mesh_path = cached_obj(cup_mesh(radius, height, wall, floor), tag)
    seg = 2.0 * (radius + pad) * np.tan(np.pi / n_seg) * 1.15
    rc = radius - 0.5 * wall + 0.5 * pad
    col = f'group="3" density="{density}" contype="{contype}" conaffinity="{conaffinity}"'
    geoms = [f'<geom type="cylinder" size="{radius + pad} {0.5 * (floor + pad)}" pos="0 0 {0.5 * (floor - pad)}" {col}/>']
    for k in range(n_seg):
        th = 2.0 * np.pi * k / n_seg
        geoms.append(f'<geom type="box" size="{0.5 * (wall + pad)} {0.5 * seg} {0.5 * height}" '
                     f'pos="{rc * np.cos(th)} {rc * np.sin(th)} {0.5 * height}" euler="0 0 {th}" {col}/>')
    geoms.append(f'<geom type="mesh" mesh="{tag}_vis" contype="0" conaffinity="0" mass="0"/>')
    xml = (f'<mujoco model="{tag}"><compiler angle="radian"/><asset><mesh name="{tag}_vis" file="{mesh_path}"/></asset>'
           f'<worldbody><body name="{tag}">{"<freejoint/>" if free else ""}{"".join(geoms)}</body></worldbody></mujoco>')
    MESH_CACHE.mkdir(parents=True, exist_ok=True)
    path = MESH_CACHE / f"{tag}_{hashlib.sha1(xml.encode()).hexdigest()[:16]}.xml"
    write_once(path, lambda p: p.write_text(xml))
    return str(path)


def panda_urdf_real_fingers() -> str:
    """Genesis's panda_bullet URDF with the fingers' placeholder inertia (0.1 kg m^2) replaced by the real values.

    The IPC soft-constraint coupling feeds back torques proportional to the link inertia, which the placeholder
    inflates ~4000x and makes the arm explode. The finger collision meshes are also moved FINGER_GAP apart so they
    do not intersect in the closed neutral pose, which libuipc refuses when rigid-rigid contact is on.
    """
    import re

    from genesis.utils.misc import get_assets_dir

    src = Path(get_assets_dir()) / "urdf" / "panda_bullet" / "panda.urdf"
    text = src.read_text().replace("package://meshes/", f"{src.parent}/meshes/")
    finger = ('<mass value="0.015"/>\n       <inertia ixx="2.375e-6" ixy="0" ixz="0" iyy="2.375e-6" iyz="0" '
              'izz="7.5e-7"/>')

    def patch(m):
        link = re.sub(r'<mass value="0.1"/>\s*<inertia [^>]*/>', finger, m.group(0))
        side = 1.0 if m.group(1) == "left" else -1.0
        rot = "0 0 0" if side > 0 else "0 0 3.14159265359"
        return re.sub(r'(<collision>\s*)(<origin [^>]*/>\s*)?',
                      lambda c: f'{c.group(1)}<origin rpy="{rot}" xyz="0 {side * FINGER_GAP:.5f} 0"/>\n      ', link)

    text = re.sub(r'<link name="panda_(left|right)finger">.*?</link>', patch, text, flags=re.S)
    MESH_CACHE.mkdir(parents=True, exist_ok=True)
    path = MESH_CACHE / f"panda_ipc_{hashlib.sha1(text.encode()).hexdigest()[:12]}.urdf"
    write_once(path, lambda p: p.write_text(text))
    return str(path)
