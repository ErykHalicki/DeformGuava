"""Procedural layouts of two interlaced ropes on a table: planar centrelines, their crossings, and vertex heights that
put the chosen rope on top at each crossing."""
from __future__ import annotations

import numpy as np

KINDS = ("cross", "twist2", "twist3", "wavy", "stacked")
N_FINE = 400


def arclen(p):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def window(p, s0, length, n=N_FINE):
    """n points evenly spaced in arc length on the stretch [s0, s0 + length] of polyline p."""
    s = arclen(p)
    t = np.linspace(s0, s0 + length, n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(p.shape[1])], 1)


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def crossings(a, b):
    """(arc position on a, arc position on b, crossing angle in [0, pi/2]) of every crossing of planar polylines a, b,
    sorted along a."""
    sa, sb = arclen(a), arclen(b)
    r, s = np.diff(a, axis=0)[:, None], np.diff(b, axis=0)[None]
    qp = b[None, :-1] - a[:-1, None]
    den = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / den
        u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / den
    out = []
    for i, j in zip(*np.nonzero((t >= 0) & (t < 1) & (u >= 0) & (u < 1) & (np.abs(den) > 1e-14))):
        ra, rb = r[i, 0], s[0, j]
        c = abs(ra[0] * rb[1] - ra[1] * rb[0]) / (np.linalg.norm(ra) * np.linalg.norm(rb))
        out.append((sa[i] + t[i, j] * (sa[i + 1] - sa[i]), sb[j] + u[i, j] * (sb[j + 1] - sb[j]),
                    float(np.arcsin(min(c, 1.0)))))
    return sorted(out)


def self_clear(p, gap):
    """No two points of p farther apart than 3 * gap along it come closer than gap."""
    s = arclen(p)
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    far = np.abs(s[:, None] - s[None]) > 3 * gap
    return bool(d[far].min() > gap) if far.any() else True


def smooth_curve(rng, length, amp, n=N_FINE):
    """Planar curve of the given length whose curvature is a random sum of three sine modes, scaled by amp."""
    s = np.linspace(0, length, n)
    k = sum(rng.uniform(-1, 1) * np.sin(np.pi * f * s / length + rng.uniform(0, 2 * np.pi)) / f for f in (1, 2, 3))
    theta = amp * np.cumsum(k) * (s[1] - s[0]) / length * 2 * np.pi
    p = np.zeros((n, 2))
    p[1:] = np.cumsum(np.stack([np.cos(theta[:-1]), np.sin(theta[:-1])], 1) * (s[1] - s[0]), 0)
    return p


def twist(rng, length, k):
    """Two ropes wound about the x axis with k crossings, splayed apart beyond the wound part."""
    w = rng.uniform(0.075, 0.090) if k == 2 else rng.uniform(0.056, 0.064)
    ar, ab = rng.uniform(0.022, 0.034 if k == 2 else 0.030, 2)
    splay = rng.uniform(0.7, 1.3)
    t = np.linspace(-0.45, 0.45, 4000)
    edge = 0.5 * k * w
    core = np.sin(np.pi * (np.clip(t, -edge, edge) + edge - 0.5 * w) / w)
    e = np.maximum(np.abs(t) - edge, 0.0)
    flare = splay * e * e / (e + 0.03) * np.sign(core)
    out = []
    for amp, sgn in ((ar, 1.0), (ab, -1.0)):
        p = np.stack([t, sgn * (amp * core + flare)], 1)
        c = np.interp(0.0, p[:, 0], arclen(p))
        out.append(window(p, c - 0.5 * length + rng.uniform(-0.02, 0.02), length))
    return out


def single_cross(rng, length):
    a = np.deg2rad(rng.uniform(45, 100))
    out = []
    for sgn in (1.0, -1.0):
        p = smooth_curve(rng, length, rng.uniform(0.0, 0.7))
        p = p - p[np.argmin(np.abs(arclen(p) - rng.uniform(0.3, 0.7) * length))]
        d = p[-1] - p[0]
        out.append(p @ rot(0.5 * sgn * a - np.arctan2(d[1], d[0])).T)
    return out


def wavy(rng, length):
    red = smooth_curve(rng, length, rng.uniform(1.2, 2.0))
    blue = smooth_curve(rng, length, rng.uniform(0.6, 1.6))
    blue = (blue - blue.mean(0)) @ rot(rng.uniform(0, 2 * np.pi)).T + rng.uniform(-0.03, 0.03, 2)
    return [red - red.mean(0), blue]


def bump_half_width(ang, radius, ramp=0.03):
    """Half length [m] of the raised stretch of the top rope at a crossing of the given angle."""
    return (2 * radius + 0.006) / max(np.sin(ang), 0.4) + ramp


def heights(paths, cross, red_on_top, z0, radius, ramp=0.03):
    """Vertex heights: z0 everywhere, raised by a rope diameter over a smooth bump on the top rope at each crossing,
    wide enough that the ropes stay apart wherever their footprints overlap."""
    z = [np.full(len(p), z0) for p in paths]
    s = [arclen(p) for p in paths]
    for (sa, sb, ang), red_top in zip(cross, red_on_top):
        k, sc = (0, sa) if red_top else (1, sb)
        flat = bump_half_width(ang, radius, ramp) - ramp
        d = np.abs(s[k] - sc)
        b = np.clip((flat + ramp - d) / ramp, 0.0, 1.0)
        z[k] = np.maximum(z[k], z0 + (2 * radius + 0.0015) * (0.5 - 0.5 * np.cos(np.pi * b)))
    return [np.concatenate([p, zz[:, None]], 1) for p, zz in zip(paths, z)]


def two_rope_layout(rng, kind, swap, length, radius, z0, bounds, max_tries=500):
    """Red and blue centrelines (N_FINE x 3) of one `kind` of layout, randomly turned and placed inside the xy box
    `bounds`. 'cross': one crossing; 'twist2' / 'twist3': wound ropes whose 2 / 3 crossings alternate over and under;
    'wavy': strongly curved ropes crossing 1-3 times in any order; 'stacked': 2-3 crossings with the same rope on
    top. `swap` pushes the red rope towards -y and the blue rope towards +y. Returns (red, blue, red_on_top)."""
    make = {"cross": single_cross, "twist2": lambda r, n: twist(r, n, 2), "twist3": lambda r, n: twist(r, n, 3),
            "wavy": wavy, "stacked": wavy}[kind]
    counts = {"cross": (1,), "twist2": (2,), "twist3": (3,), "wavy": (1, 2, 3), "stacked": (2, 3)}[kind]
    lo, hi = (np.asarray(b, float) for b in bounds)
    for _ in range(max_tries):
        red, blue = make(rng, length)
        cross = crossings(red, blue)
        if len(cross) not in counts or min(c[2] for c in cross) < np.deg2rad(50):
            continue
        sa, sb = np.array([c[0] for c in cross]), np.sort([c[1] for c in cross])
        if len(cross) > 1 and min(np.diff(sa).min(), np.diff(sb).min()) < 0.06:
            continue
        if not (self_clear(red, 2 * radius + 0.004) and self_clear(blue, 2 * radius + 0.004)):
            continue
        a = rng.uniform(0, 2 * np.pi)
        red, blue = red @ rot(a).T, blue @ rot(a).T
        both = np.concatenate([red, blue])
        s_lo, s_hi = lo - both.min(0), hi - both.max(0)
        if np.any(s_lo > s_hi):
            continue
        shift = rng.uniform(s_lo, s_hi)
        if swap:
            if red[:, 1].mean() > blue[:, 1].mean():
                red, blue = red * [1, -1], blue * [1, -1]
                s_lo[1], s_hi[1] = -s_hi[1], -s_lo[1]
                shift[1] = rng.uniform(s_lo[1], s_hi[1])
            if not ((red[:, 1] + shift[1] < -0.10).any() and (blue[:, 1] + shift[1] > 0.10).any()):
                continue
        red, blue = red + shift, blue + shift
        if kind == "stacked":
            top = [bool(rng.random() < 0.5)] * len(cross)
        elif kind == "wavy":
            top = [bool(t) for t in rng.random(len(cross)) < 0.5]
        else:
            first = bool(rng.random() < 0.5)
            top = [first ^ bool(i % 2) for i in range(len(cross))]
        ends = [min(c[0] if t else c[1], length - (c[0] if t else c[1])) - bump_half_width(c[2], radius)
                for c, t in zip(cross, top)]
        if min(ends) < 0.012 or min(min(c[0], c[1], length - c[0], length - c[1]) for c in cross) < 0.04:
            continue
        r3, b3 = heights([red, blue], cross, top, z0, radius)
        if np.min(np.linalg.norm(r3[:, None] - b3[None], axis=2)) < 2 * radius + 0.0005:
            continue
        return r3, b3, top
    raise RuntimeError(f"no '{kind}' rope layout found in {max_tries} tries")
