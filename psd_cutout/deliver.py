"""Photo + matte -> layered PSD, and TIFF/JPEG with an embedded clipping path."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import embed, psd, resources, trace


def load_matte(path_or_image) -> np.ndarray:
    """A matte as float32 in [0, 1].

    Accepts a greyscale image, an RGB image of a greyscale matte, or an RGBA
    cutout (its alpha is used when the alpha is not uniform).
    """
    im = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        a = np.asarray(im.convert("RGBA"))[:, :, 3]
        if a.min() != a.max():
            return a.astype(np.float32) / 255.0
    if im.mode in ("I;16", "I;16B", "I"):
        a = np.asarray(im, dtype=np.float32)
        return np.clip(a / (65535.0 if a.max() > 255 else 255.0), 0, 1)
    return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


def _bilinear(m: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Matte value at pixel-space points (pixel centres at +0.5)."""
    h, w = m.shape
    gx = np.clip(x - 0.5, 0, w - 1)
    gy = np.clip(y - 0.5, 0, h - 1)
    x0 = np.floor(gx).astype(int)
    y0 = np.floor(gy).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = gx - x0, gy - y0
    top = m[y0, x0] * (1 - fx) + m[y0, x1] * fx
    bot = m[y1, x0] * (1 - fx) + m[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def edge_error(subpaths: list[trace.Subpath], matte: np.ndarray, level: float = 0.5,
               reach: float = 4.0, step: float = 0.05) -> dict:
    """Distance from the path to the matte's ``level`` edge, in pixels.

    Measured independently of the tracer: at points along the bezier curve,
    the matte is sampled (bilinear) along the curve's normal and the nearest
    crossing of ``level`` is found. A point with no crossing within ``reach``
    pixels counts as ``reach``.
    """
    errs = []
    s = np.arange(-reach, reach + step / 2, step)
    for sub in subpaths:
        pts = trace.flatten(sub, per_segment=16)
        tang = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
        nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
        xs = pts[:, 0:1] + nrm[:, 0:1] * s[None, :]
        ys = pts[:, 1:2] + nrm[:, 1:2] * s[None, :]
        v = _bilinear(matte.astype(np.float64), xs, ys) - level
        cross = (v[:, :-1] * v[:, 1:]) <= 0
        # crossing position interpolated within each step
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(cross, v[:, :-1] / (v[:, :-1] - v[:, 1:]), np.nan)
        pos = s[None, :-1] + frac * step
        dist = np.where(cross, np.abs(pos), np.inf)
        best = np.min(np.nan_to_num(dist, nan=np.inf), axis=1)
        errs.append(np.minimum(best, reach))
    e = np.concatenate(errs) if errs else np.array([reach])
    return {"mean_px": float(e.mean()), "p95_px": float(np.percentile(e, 95)),
            "max_px": float(e.max()), "samples": int(e.size)}


def rasterise(subpaths: list[trace.Subpath], width: int, height: int, supersample: int = 4) -> np.ndarray:
    """Even-odd fill of the path, as coverage in [0, 1]."""
    ss = supersample
    acc = np.zeros((height * ss, width * ss), dtype=bool)
    for sub in subpaths:
        pts = trace.flatten(sub, per_segment=24) * ss
        im = Image.new("1", (width * ss, height * ss), 0)
        ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=1)
        acc ^= np.asarray(im, dtype=bool)
    return acc.reshape(height, ss, width, ss).mean(axis=(1, 3))


def area_iou(subpaths: list[trace.Subpath], matte: np.ndarray, level: float = 0.5) -> float:
    h, w = matte.shape
    a = rasterise(subpaths, w, h) >= 0.5
    b = matte >= level
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 1.0


@dataclass
class Result:
    files: dict = field(default_factory=dict)
    subpaths: int = 0
    holes: int = 0
    knots: int = 0
    edge: dict = field(default_factory=dict)
    iou: float = 0.0
    path_name: str = ""


def _hex(colour) -> tuple[int, int, int]:
    if isinstance(colour, str):
        c = colour.lstrip("#")
        if len(c) != 6:
            raise ValueError("background colour must be #rrggbb")
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    return tuple(int(v) for v in colour)


def make_shadow(matte: np.ndarray, strength: float = 0.35, blur: float | None = None,
                offset: float | None = None) -> np.ndarray:
    """A soft drop shadow (alpha, uint8) below the subject."""
    h, w = matte.shape
    ys, xs = np.nonzero(matte >= 0.5)
    if ys.size == 0:
        return np.zeros((h, w), np.uint8)
    size = float(max(ys.max() - ys.min(), xs.max() - xs.min()))
    blur = blur if blur is not None else max(2.0, size * 0.03)
    offset = offset if offset is not None else max(1.0, size * 0.02)
    im = Image.fromarray((matte * 255).astype(np.uint8), "L")
    im = im.transform(im.size, Image.AFFINE, (1, 0, 0, 0, 1, -offset), resample=Image.BILINEAR)
    im = im.filter(ImageFilter.GaussianBlur(blur))
    return (np.asarray(im, dtype=np.float32) * strength).clip(0, 255).astype(np.uint8)


def make_deliverables(photo, matte, out_dir: str, stem: str, *,
                      formats: tuple[str, ...] = ("psd", "tif", "jpg"),
                      background="#ffffff", shadow: bool = False,
                      tolerance: float = 0.4, corner_angle: float = 60.0,
                      path_name: str = "Clipping path", flatness: float = 0.2,
                      dpi: float | None = None, flat_source: str = "photo",
                      jpeg_quality: int = 95, max_edge_px: float | None = None) -> Result:
    """Write the requested deliverables; return paths and measured fit.

    ``flat_source`` picks what the TIFF/JPEG show under their clipping path:
    ``"photo"`` (the untouched photo; the path does the cutting, which is
    what print and layout tools expect) or ``"composite"`` (the product on
    the background colour).

    ``max_edge_px``: refuse, before writing anything, when the traced path is
    further than this from the matte's edge anywhere (a noisy or blocky
    matte gives a path nobody should be sent).
    """
    unknown = set(formats) - {"psd", "tif", "jpg"}
    if unknown:
        raise ValueError(f"unknown formats: {sorted(unknown)}")
    if flat_source not in ("photo", "composite"):
        raise ValueError("flat_source must be 'photo' or 'composite'")
    photo_im = photo if isinstance(photo, Image.Image) else Image.open(photo)
    if dpi is None:
        dpi = float(photo_im.info.get("dpi", (300, 300))[0]) or 300.0
    rgb = np.asarray(photo_im.convert("RGB"))
    m = load_matte(matte)
    h, w = m.shape
    if rgb.shape[:2] != (h, w):
        raise ValueError(f"photo is {rgb.shape[1]}x{rgb.shape[0]} but the matte is {w}x{h}")
    if not (m >= 0.5).any():
        raise ValueError("the matte is empty: nothing at or above 50% coverage")

    subs = trace.trace_matte(m, tolerance=tolerance, corner_angle=corner_angle)
    res = Result(path_name=path_name, subpaths=len(subs),
                 holes=sum(s.hole for s in subs), knots=sum(len(s.knots) for s in subs))
    res.edge = edge_error(subs, m)
    res.iou = area_iou(subs, m)
    if max_edge_px is not None and res.edge["max_px"] > max_edge_px:
        raise ValueError(
            f"the traced path is up to {res.edge['max_px']:.2f} px from the matte's edge "
            f"(limit {max_edge_px} px); clean up the matte or raise the limit")
    blocks = resources.build_resources(subs, w, h, path_name=path_name,
                                       clipping=True, flatness=flatness, dpi=dpi)

    bg = np.empty_like(rgb)
    bg[:] = _hex(background)
    matte8 = np.round(m * 255).astype(np.uint8)
    comp = bg.astype(np.float32)
    shadow_a = make_shadow(m) if shadow else None
    if shadow_a is not None:
        sa = shadow_a.astype(np.float32)[:, :, None] / 255.0
        comp = comp * (1 - sa)
    a = m[:, :, None]
    comp = comp * (1 - a) + rgb.astype(np.float32) * a
    comp8 = np.round(comp).clip(0, 255).astype(np.uint8)

    os.makedirs(out_dir, exist_ok=True)
    if "psd" in formats:
        layers = [
            psd.Layer("Original photo", rgb, visible=False),
            psd.Layer("Background", bg),
        ]
        if shadow_a is not None:
            layers.append(psd.Layer("Shadow", np.zeros_like(rgb), alpha=shadow_a))
        layers.append(psd.Layer("Product", rgb, mask=matte8))
        p = os.path.join(out_dir, stem + ".psd")
        psd.write_psd(p, w, h, layers, comp8, blocks)
        res.files["psd"] = p
    flat = Image.fromarray(rgb if flat_source == "photo" else comp8, "RGB")
    if "tif" in formats:
        p = os.path.join(out_dir, stem + ".tif")
        embed.save_tiff(p, flat, blocks, dpi=dpi)
        res.files["tif"] = p
    if "jpg" in formats:
        p = os.path.join(out_dir, stem + ".jpg")
        embed.save_jpeg(p, flat, blocks, dpi=dpi, quality=jpeg_quality)
        res.files["jpg"] = p
    return res
