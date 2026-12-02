"""Particle samplers and container meshes for the DaXBench-style scenes."""
from __future__ import annotations

import numpy as np


def lattice(lo, hi, spacing):
    axes = [np.arange(l + 0.5 * spacing, h, spacing) for l, h in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def rope_points(centerline: np.ndarray, radius: float, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Particles filling a tube around a polyline, plus each particle slice's normalised arc length."""
    seg = np.diff(centerline, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seglen)])
    n_slices = max(2, int(round(s[-1] / spacing)))
    ss = (np.arange(n_slices) + 0.5) * s[-1] / n_slices
    c = np.stack([np.interp(ss, s, centerline[:, k]) for k in range(3)], -1)
    t = np.stack([np.interp(ss, s[:-1] + 0.5 * seglen, seg[:, k] / seglen) for k in range(3)], -1)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    up = np.array([0.0, 0.0, 1.0])
    n1 = np.cross(t, up)
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True) + 1e-12
    n2 = np.cross(t, n1)
    g = np.arange(-radius + 0.5 * spacing, radius, spacing)
    uu, vv = np.meshgrid(g, g, indexing="ij")
    keep = uu**2 + vv**2 <= radius**2 * 1.05
    uu, vv = uu[keep], vv[keep]
    pts = c[:, None, :] + uu[None, :, None] * n1[:, None, :] + vv[None, :, None] * n2[:, None, :]
    return pts.reshape(-1, 3), np.repeat(ss / s[-1], len(uu))


def sheet_points(mask_fn, half_extent_xy, thickness, spacing, z0):
    """Thin plate of particles whose in-plane footprint satisfies mask_fn(x, y)."""
    pts = lattice((-half_extent_xy[0], -half_extent_xy[1], 0.0), (half_extent_xy[0], half_extent_xy[1], thickness),
                  spacing)
    pts = pts[mask_fn(pts[:, 0], pts[:, 1])]
    pts[:, 2] += z0
    return pts


def tshirt_mask(x, y, scale=1.0):
    """T-shirt silhouette in a 1x1 box (x across shoulders, y from hem (-) to collar (+))."""
    x, y = x / scale, y / scale
    body = (np.abs(x) <= 0.25) & (y >= -0.5) & (y <= 0.35)
    sleeves = (np.abs(x) <= 0.5) & (y >= 0.1) & (y <= 0.35) & (y >= 0.1 + 0.6 * (np.abs(x) - 0.25))
    collar = (x**2 + (y - 0.38) ** 2) <= 0.1**2
    return (body | sleeves) & ~collar


def cup_mesh(radius: float, height: float, wall: float, floor: float, segments: int = 48):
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
    tri_arr = np.array(tris, dtype=np.int32)
    return verts, tri_arr.reshape(-1)


def cylinder_fill(radius, z_lo, z_hi, spacing, center=(0.0, 0.0)):
    pts = lattice((-radius, -radius, z_lo), (radius, radius, z_hi), spacing)
    pts = pts[pts[:, 0] ** 2 + pts[:, 1] ** 2 <= radius**2]
    pts[:, 0] += center[0]
    pts[:, 1] += center[1]
    return pts
