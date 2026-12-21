"""Images for the code harness: what ``show`` accepts, how it is downscaled, and what ``annotate`` draws."""
from __future__ import annotations

import numpy as np

PALETTE = [((0, 230, 0), "green"), ((255, 140, 0), "orange"), ((40, 120, 255), "blue"), ((255, 255, 255), "white"),
           ((255, 40, 40), "red"), ((150, 90, 255), "purple")]
EFFECTOR_COLOURS = {"ee": ((255, 0, 255), "magenta"), "approach": ((255, 255, 0), "yellow"),
                    "fingertips": ((0, 255, 255), "cyan")}


def vector3(value, what):
    try:
        v = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{what} must be 3 numbers, got {value!r}") from err
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{what} must be 3 finite numbers, got {value!r}")
    return v


def _depth(value):
    d = 0
    while isinstance(value, list | tuple | np.ndarray) and len(value):
        value, d = value[0], d + 1
    return d


def labelled(value, prefix, item_depth, parse):
    """annotate()'s {label: item} or list of items (one item alone too) as {label: parsed}."""
    if value is None:
        return {}
    if isinstance(value, dict):
        items = [(str(k), v) for k, v in value.items()]
    elif isinstance(value, list | tuple | np.ndarray):
        items = list(enumerate([value] if _depth(value) == item_depth else list(value)))
        items = [(f"{prefix}{i}", v) for i, v in items]
    else:
        raise ValueError(f"expected {{label: item}} or a list of items, got {type(value).__name__}")
    return {k: parse(v, k) for k, v in items}


def line(value, label):
    try:
        ends = list(value)
    except TypeError:
        ends = []
    if len(ends) != 2:
        raise ValueError(f"line {label!r} must be [[x, y, z], [x, y, z]], got {value!r}")
    return np.stack([vector3(e, f"line {label!r} end") for e in ends])


def box(value, label):
    try:
        b = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        b = np.zeros(0)
    if b.shape != (4,) or not np.isfinite(b).all() or b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError(f"box {label!r} must be [x0, y0, x1, y1] pixels with x0 < x1, y0 < y1, got {value!r}")
    return b


def mask(value, label, shape):
    m = np.asarray(value)
    if m.shape != shape:
        raise ValueError(f"mask {label!r} is {'x'.join(map(str, m.shape[::-1]))}; it must be on the camera's "
                         f"full frame, {shape[1]}x{shape[0]} (W x H)")
    return m.astype(bool) if m.dtype == bool else m > 0.5


def segment_item(value, i, shape):
    """One of arm.segment()'s instances -> (label, (mask, box, text))."""
    if not isinstance(value, dict) or "mask" not in value:
        raise ValueError(f"segments[{i}] must be one of segment()'s results, {{score, box, mask}}")
    b = box(value["box"], f"#{i}") if value.get("box") is not None else None
    score = value.get("score")
    text = f"#{i}" + (f" {float(score):.2f}" if score is not None else "")
    return f"#{i}", (mask(value["mask"], f"#{i}", shape), b, text)


def _put(image, text, org, colour):
    import cv2

    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)


def draw_point(image, p, colour, text, dot=False):
    import cv2

    if dot:
        cv2.circle(image, p, 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, p, 5, colour, -1, cv2.LINE_AA)
    else:
        cv2.drawMarker(image, p, (0, 0, 0), cv2.MARKER_CROSS, 14, 4, cv2.LINE_AA)
        cv2.drawMarker(image, p, colour, cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
    if text:
        _put(image, text, (p[0] + 7, p[1] - 7), colour)


def draw_line(image, p0, p1, colour, text, arrow=True):
    import cv2

    if arrow:
        cv2.arrowedLine(image, p0, p1, (0, 0, 0), 4, cv2.LINE_AA, tipLength=0.3)
        cv2.arrowedLine(image, p0, p1, colour, 2, cv2.LINE_AA, tipLength=0.3)
    else:
        cv2.line(image, p0, p1, colour, 1, cv2.LINE_AA)
        for p in (p0, p1):
            cv2.circle(image, p, 4, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(image, p, 3, colour, -1, cv2.LINE_AA)
    if text:
        _put(image, text, (p1[0] + 7, p1[1] - 7), colour)


def draw_box(image, b, colour, text):
    import cv2

    x0, y0, x1, y1 = (int(round(c)) for c in b)
    cv2.rectangle(image, (x0, y0), (x1, y1), (0, 0, 0), 4)
    cv2.rectangle(image, (x0, y0), (x1, y1), colour, 2)
    if text:
        _put(image, text, (x0 + 2, max(12, y0 - 5)), colour)


def draw_mask(image, m, colour, text):
    import cv2

    if not m.any():
        return
    image[m] = (0.55 * image[m] + 0.45 * np.array(colour)).astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, colour, 1, cv2.LINE_AA)
    if text:
        vs, us = np.nonzero(m)
        _put(image, text, (int(us.min()), max(12, int(vs.min()) - 5)), colour)


def to_rgb(value):
    """An image array as uint8 HxWx3 for show(): HxW (grey), HxWx1, HxWx3 (RGB) or HxWx4 (alpha dropped). uint8 is
    kept as it is and bool becomes 0/255; any other number is scaled from its own min (0) to max (255), with NaN and
    inf black."""
    try:
        a = np.asarray(value)
    except Exception as err:
        raise ValueError(f"show() takes a camera name or an image array, got {type(value).__name__}") from err
    if a.ndim == 3 and a.shape[-1] in (1, 4):
        a = a[..., 0] if a.shape[-1] == 1 else a[..., :3]
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[-1] != 3) or 0 in a.shape:
        raise ValueError("show() takes a camera name or an image array HxW, HxWx1, HxWx3 or HxWx4, "
                         f"got {type(value).__name__} of shape {a.shape}")
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
    elif a.dtype != np.uint8:
        if not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a):
            raise ValueError(f"show() needs a numeric or bool image, got dtype {a.dtype}")
        f = a.astype(np.float64)
        ok = np.isfinite(f)
        out = np.zeros(f.shape, np.uint8)
        if ok.any():
            lo, hi = f[ok].min(), f[ok].max()
            if hi > lo:
                out[ok] = np.round((f[ok] - lo) / (hi - lo) * 255).astype(np.uint8)
        a = out
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    return np.ascontiguousarray(a)


def downscale(image, max_side):
    """``image`` with its longest side at most ``max_side`` pixels (never upscaled)."""
    from PIL import Image

    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return np.ascontiguousarray(image)
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(np.ascontiguousarray(image)).resize(size, Image.BILINEAR))


def jpeg(image, quality):
    """JPEG bytes of an RGB uint8 image."""
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
