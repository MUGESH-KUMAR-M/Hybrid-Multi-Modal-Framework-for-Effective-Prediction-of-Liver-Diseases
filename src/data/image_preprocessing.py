"""
Ultrasound image acquisition-shortcut removal and audit utilities.

Integrated from HepatoFusion (`notebooks/hepatofusion_main.ipynb`):
    - `fan_bbox`: locates the ultrasound fan bounding box.
    - `crop_fan`: crops to the fan, pads to square, and resizes to remove frame/zoom shortcuts.
    - `overlay_mask` / `overlay_stats`: detects on-screen sonographer marks (calipers, text, color).
    - `clean_overlays`: inpaints detected marks using a local median filter.
    - `inner_window`: extracts a central square tissue window inside the fan to remove
      fan outline, aspect ratio, and zoom shortcuts.
    - `preprocess_image`: unified dispatcher for 'raw', 'crop', 'inner', and '+clean' variants.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def fan_bbox(im: Image.Image, thr: int = 12, shrink: int = 4) -> Tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of the largest bright connected region (ultrasound fan)."""
    g = np.asarray(
        im.convert("L").resize((max(1, im.size[0] // shrink), max(1, im.size[1] // shrink)))
    )
    m = ndi.binary_opening(g > thr, iterations=1)
    lab, n = ndi.label(m)
    if n == 0:
        return (0, 0, im.size[0], im.size[1])
    k = 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    rows, cols = ndi.find_objects((lab == k).astype(int))[0]
    return (
        cols.start * shrink,
        rows.start * shrink,
        min(im.size[0], cols.stop * shrink),
        min(im.size[1], rows.stop * shrink),
    )


def crop_fan(im: Image.Image, size: int = 224) -> Image.Image:
    """Crop to the fan, pad to square with black, and resize to a single fixed resolution."""
    x0, y0, x1, y1 = fan_bbox(im)
    c = im.convert("RGB").crop((x0, y0, x1, y1))
    w, h = c.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(c, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def overlay_mask(
    im: Image.Image,
    max_area_frac: float = 3e-4,
    min_area: int = 3,
    sat_thr: int = 235,
    color_thr: int = 40,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detect small pure-white or colored on-screen annotations (calipers, text, scale ticks)."""
    a = np.asarray(im.convert("RGB")).astype(np.int16)
    H, W = a.shape[:2]
    lab, n = ndi.label(a.min(2) >= sat_thr, structure=np.ones((3, 3)))
    area = np.bincount(lab.ravel(), minlength=n + 1)
    ok = (area >= min_area) & (area <= max(min_area, int(max_area_frac * H * W)))
    ok[0] = False
    return ok[lab], (a.max(2) - a.min(2)) >= color_thr, lab, ok


def overlay_stats(im: Image.Image) -> Dict[str, float | int]:
    """Compute per-image counts and fraction of detected on-screen annotation marks."""
    white, colored, lab, ok = overlay_mask(im)
    x0, y0, x1, y1 = fan_bbox(im)
    objs = ndi.find_objects(lab)
    n_in = n_out = 0
    for k in np.where(ok)[0]:
        sl = objs[k - 1]
        cy = (sl[0].start + sl[0].stop) / 2
        cx = (sl[1].start + sl[1].stop) / 2
        if x0 <= cx < x1 and y0 <= cy < y1:
            n_in += 1
        else:
            n_out += 1
    return {
        "overlay_in_fan": n_in,
        "overlay_outside": n_out,
        "colored_px": int(colored.sum()),
        "marked_frac": float((white | colored).mean()),
    }


def clean_overlays(im: Image.Image, median_size: int = 11) -> Image.Image:
    """Inpaint detected on-screen marks using a local median filter and return grey RGB."""
    white, colored, _, _ = overlay_mask(im)
    g = np.asarray(im.convert("L"), dtype=np.uint8)
    m = ndi.binary_dilation(white | colored, iterations=2)
    if m.any():
        g = np.where(m, ndi.median_filter(g, size=median_size), g).astype(np.uint8)
    return Image.fromarray(g).convert("RGB")


def inner_window(
    im: Image.Image,
    size: int = 224,
    inner_window_frac: Tuple[float, float] = (0.5, 0.40),
) -> Image.Image:
    """Extract a central square window of tissue inside the ultrasound fan.

    Removes fan outline, aspect ratio, and frame zoom shortcuts.
    """
    side_f, top_f = inner_window_frac
    x0, y0, x1, y1 = fan_bbox(im)
    h = y1 - y0
    s = max(1, int(side_f * h))
    cx = (x0 + x1) // 2
    ya = y0 + int(top_f * h)
    xa = max(0, cx - s // 2)
    return im.convert("RGB").crop((xa, ya, xa + s, ya + s)).resize(
        (size, size), Image.Resampling.LANCZOS
    )


def preprocess_image(
    im: Image.Image,
    preproc: str = "inner+clean",
    size: int = 224,
    inner_window_frac: Tuple[float, float] = (0.5, 0.40),
) -> Image.Image:
    """Apply ultrasound preprocessing: base in {'raw', 'crop', 'inner'} + optional '+clean'."""
    clean = preproc.endswith("+clean")
    base = preproc.replace("+clean", "")
    im = clean_overlays(im) if clean else im.convert("RGB")
    if base == "raw":
        return im
    if base == "crop":
        return crop_fan(im, size=size)
    if base == "inner":
        return inner_window(im, size=size, inner_window_frac=inner_window_frac)
    raise ValueError(f"Unknown preprocessing {preproc!r}")
