"""Turn a matte into closed outlines, then into smooth bezier paths.

Two steps:

1. ``matte_contours`` runs marching squares on the matte at a level (0.5 by
   default). A soft matte gives sub-pixel edge positions for free, because
   the crossing point is interpolated between pixel centres.
2. ``fit_closed`` fits cubic beziers to each outline with Philip Schneider's
   algorithm ("An Algorithm for Automatically Fitting Digitized Curves",
   Graphics Gems, 1990), splitting first at corners so a sharp product edge
   stays sharp.

Coordinates are in pixels, x right and y down, with (0, 0) at the top-left
corner of the top-left pixel. A pixel centre is at (col + 0.5, row + 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Knot:
    """One anchor of a bezier path, with its two control points.

    ``into`` controls the segment arriving at the anchor, ``out`` the one
    leaving it. ``smooth`` means the three points are collinear (Photoshop's
    "linked" knot); a corner is unlinked.
    """

    into: tuple[float, float]
    anchor: tuple[float, float]
    out: tuple[float, float]
    smooth: bool


@dataclass
class Subpath:
    knots: list[Knot]
    closed: bool = True
    hole: bool = False


# ---------------------------------------------------------------- contours


def matte_contours(matte: np.ndarray, level: float = 0.5) -> list[np.ndarray]:
    """Closed outlines of ``matte >= level`` as (N, 2) arrays of (x, y).

    The matte is padded with zeros, so a shape touching the image edge still
    gives a closed outline (it runs along the border). Saddle cells are
    resolved by the cell's mean value, which keeps diagonal touches joined
    when the centre is inside.
    """
    m = np.asarray(matte, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError("matte must be 2-D")
    p = np.pad(m, 1, constant_values=0.0)
    inside = p >= level
    # Corners of each cell: a=(r,c) b=(r,c+1) c=(r+1,c+1) d=(r+1,c)
    a, b = inside[:-1, :-1], inside[:-1, 1:]
    c, d = inside[1:, 1:], inside[1:, :-1]
    case = a.astype(np.uint8) | (b << 1) | (c << 2) | (d << 3)
    rows, cols = np.nonzero((case != 0) & (case != 15))

    def h_point(r: int, cc: int) -> tuple[float, float]:
        # edge between padded pixels (r, cc) and (r, cc + 1)
        v0, v1 = p[r, cc], p[r, cc + 1]
        t = (level - v0) / (v1 - v0)
        return (cc + t - 0.5, r - 0.5)

    def v_point(r: int, cc: int) -> tuple[float, float]:
        v0, v1 = p[r, cc], p[r + 1, cc]
        t = (level - v0) / (v1 - v0)
        return (cc - 0.5, r + t - 0.5)

    # Edges of cell (r, c): top=('h', r, c) right=('v', r, c+1)
    #                       bottom=('h', r+1, c) left=('v', r, c)
    # Each case lists segments as (from_edge, to_edge), oriented so the
    # inside of the shape is on the right when walking (y down image space).
    T, R, B, L = 0, 1, 2, 3
    table = {
        1: [(L, T)], 2: [(T, R)], 3: [(L, R)], 4: [(R, B)],
        6: [(T, B)], 7: [(L, B)], 8: [(B, L)], 9: [(B, T)],
        11: [(B, R)], 12: [(R, L)], 13: [(R, T)], 14: [(T, L)],
    }
    nxt: dict[tuple, tuple] = {}
    for r, cc in zip(rows.tolist(), cols.tolist()):
        k = int(case[r, cc])
        keys = (("h", r, cc), ("v", r, cc + 1), ("h", r + 1, cc), ("v", r, cc))
        if k in (5, 10):
            centre = (p[r, cc] + p[r, cc + 1] + p[r + 1, cc] + p[r + 1, cc + 1]) / 4
            joined = centre >= level
            if k == 5:  # a and c inside
                segs = [(L, B), (R, T)] if joined else [(L, T), (R, B)]
            else:  # b and d inside
                segs = [(T, L), (B, R)] if joined else [(T, R), (B, L)]
        else:
            segs = table[k]
        for f, t in segs:
            nxt[keys[f]] = keys[t]

    def point(key: tuple) -> tuple[float, float]:
        kind, r, cc = key
        return h_point(r, cc) if kind == "h" else v_point(r, cc)

    loops: list[np.ndarray] = []
    seen: set = set()
    for start in nxt:
        if start in seen:
            continue
        pts = []
        key = start
        while key not in seen:
            seen.add(key)
            pts.append(point(key))
            key = nxt.get(key)
            if key is None:  # cannot happen on a padded matte; be safe
                break
        if len(pts) >= 3:
            loops.append(np.asarray(pts, dtype=np.float64))
    return loops


def signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def point_in_polygon(pt: tuple[float, float], poly: np.ndarray) -> bool:
    x, y = pt
    xs, ys = poly[:, 0], poly[:, 1]
    xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (ys2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = xs + (y - ys) * (xs2 - xs) / (ys2 - ys)
    return bool(np.count_nonzero(cond & (x < xint)) % 2)


# ---------------------------------------------------------------- fitting


def _resample(loop: np.ndarray, spacing: float) -> np.ndarray:
    closed = np.vstack([loop, loop[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    n = max(8, int(round(total / spacing)))
    t = np.linspace(0.0, total, n, endpoint=False)
    x = np.interp(t, s, closed[:, 0])
    y = np.interp(t, s, closed[:, 1])
    return np.column_stack([x, y])


def _smooth(pts: np.ndarray, sigma: float, keep: np.ndarray | None = None) -> np.ndarray:
    """Circular gaussian smoothing of a closed polyline; ``keep`` points stay."""
    if sigma <= 0:
        return pts.copy()
    radius = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    n = len(pts)
    idx = (np.arange(n)[:, None] + np.arange(-radius, radius + 1)[None, :]) % n
    out = np.einsum("nk,k->n", pts[idx, 0], k), np.einsum("nk,k->n", pts[idx, 1], k)
    out = np.column_stack(out)
    if keep is not None:
        out[keep] = pts[keep]
    return out


def _corners(pts: np.ndarray, window: int, angle_deg: float) -> np.ndarray:
    """Indices where the outline turns sharply, local maxima only."""
    n = len(pts)
    if n < 2 * window + 3:
        return np.array([], dtype=int)
    before = pts - np.roll(pts, window, axis=0)
    after = np.roll(pts, -window, axis=0) - pts
    nb = np.linalg.norm(before, axis=1)
    na = np.linalg.norm(after, axis=1)
    cosang = np.einsum("ij,ij->i", before, after) / np.maximum(nb * na, 1e-12)
    turn = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    cand = np.nonzero(turn >= angle_deg)[0]
    keep = []
    for i in cand:
        lo, hi = i - window, i + window
        neigh = turn[np.arange(lo, hi + 1) % n]
        if turn[i] >= neigh.max() - 1e-9:
            # one per plateau: skip if a kept corner is within the window
            if keep and min((i - keep[-1]) % n, (keep[-1] - i) % n) <= window:
                continue
            keep.append(int(i))
    if len(keep) > 1 and (keep[0] - keep[-1]) % n <= window:
        keep.pop()
    return np.array(sorted(keep), dtype=int)


def _bez(ctrl: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = t[:, None]
    mt = 1 - t
    return (mt**3) * ctrl[0] + 3 * (mt**2) * t * ctrl[1] + 3 * mt * (t**2) * ctrl[2] + (t**3) * ctrl[3]


def _bez_d1(ctrl: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = t[:, None]
    mt = 1 - t
    return 3 * (mt**2) * (ctrl[1] - ctrl[0]) + 6 * mt * t * (ctrl[2] - ctrl[1]) + 3 * (t**2) * (ctrl[3] - ctrl[2])


def _bez_d2(ctrl: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = t[:, None]
    return 6 * (1 - t) * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + 6 * t * (ctrl[3] - 2 * ctrl[2] + ctrl[1])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _chord_params(d: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(d, axis=0), axis=1)
    u = np.concatenate([[0.0], np.cumsum(seg)])
    return u / u[-1] if u[-1] > 0 else np.linspace(0, 1, len(d))


def _generate(d: np.ndarray, u: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    p0, p3 = d[0], d[-1]
    b0 = (1 - u) ** 3
    b1 = 3 * u * (1 - u) ** 2
    b2 = 3 * u**2 * (1 - u)
    b3 = u**3
    a1 = t1[None, :] * b1[:, None]
    a2 = t2[None, :] * b2[:, None]
    c00 = float(np.einsum("ij,ij->", a1, a1))
    c01 = float(np.einsum("ij,ij->", a1, a2))
    c11 = float(np.einsum("ij,ij->", a2, a2))
    tmp = d - (p0[None, :] * (b0 + b1)[:, None] + p3[None, :] * (b2 + b3)[:, None])
    x0 = float(np.einsum("ij,ij->", a1, tmp))
    x1 = float(np.einsum("ij,ij->", a2, tmp))
    det = c00 * c11 - c01 * c01
    alpha_l = alpha_r = 0.0
    if abs(det) > 1e-12:
        alpha_l = (x0 * c11 - x1 * c01) / det
        alpha_r = (c00 * x1 - c01 * x0) / det
    seg_len = float(np.linalg.norm(p3 - p0))
    eps = 1e-6 * seg_len
    if alpha_l < eps or alpha_r < eps:
        alpha_l = alpha_r = seg_len / 3.0
    return np.array([p0, p0 + t1 * alpha_l, p3 + t2 * alpha_r, p3])


def _max_error(d: np.ndarray, ctrl: np.ndarray, u: np.ndarray) -> tuple[float, int]:
    err = np.sum((_bez(ctrl, u) - d) ** 2, axis=1)
    err[0] = err[-1] = 0.0
    i = int(np.argmax(err))
    return float(err[i]), i


def _reparam(d: np.ndarray, ctrl: np.ndarray, u: np.ndarray) -> np.ndarray:
    q = _bez(ctrl, u) - d
    q1 = _bez_d1(ctrl, u)
    q2 = _bez_d2(ctrl, u)
    num = np.einsum("ij,ij->i", q, q1)
    den = np.einsum("ij,ij->i", q1, q1) + np.einsum("ij,ij->i", q, q2)
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.where(np.abs(den) > 1e-12, num / den, 0.0)
    return np.clip(u - step, 0.0, 1.0)


def _stays_on_data(ctrl: np.ndarray, d: np.ndarray, err2: float, samples: int = 33) -> bool:
    """True when every point of the curve is near the data polyline.

    Schneider's test only measures data -> curve, so a curve that passes
    every data point but loops or bulges between them would be accepted.
    This is the other direction, against the polyline's segments.
    """
    pts = _bez(ctrl, np.linspace(0.0, 1.0, samples))
    a, b = d[:-1], d[1:]
    ab = b - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("pij,ij->pi", ap, ab) / ab2[None, :], 0.0, 1.0)
    near = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    dist2 = np.min(np.sum((pts[:, None, :] - near) ** 2, axis=2), axis=1)
    limit = (np.sqrt(err2) + 0.25) ** 2
    return bool(np.max(dist2) <= limit)


def _fit_cubic(d: np.ndarray, t1: np.ndarray, t2: np.ndarray, err2: float, depth: int = 0) -> list[np.ndarray]:
    if len(d) == 2:
        # Too short to bend: a straight segment cannot loop past the data.
        return [np.array([d[0], d[0] + (d[1] - d[0]) / 3, d[1] - (d[1] - d[0]) / 3, d[1]])]
    u = _chord_params(d)
    ctrl = _generate(d, u, t1, t2)
    max_e, split = _max_error(d, ctrl, u)
    if max_e < err2 and _stays_on_data(ctrl, d, err2):
        return [ctrl]
    if max_e < err2 * 16:
        for _ in range(20):
            u = _reparam(d, ctrl, u)
            if np.any(np.diff(u) < 0):
                break
            ctrl = _generate(d, u, t1, t2)
            max_e, split = _max_error(d, ctrl, u)
            if max_e < err2 and _stays_on_data(ctrl, d, err2):
                return [ctrl]
    if depth > 40:
        return [ctrl]
    if max_e < err2:
        # Every data point is close but the curve wanders off between them:
        # split in the middle of the run instead.
        split = len(d) // 2
    split = min(max(split, 1), len(d) - 2)
    tc = _unit(d[split - 1] - d[split + 1])
    left = _fit_cubic(d[: split + 1], t1, tc, err2, depth + 1)
    right = _fit_cubic(d[split:], -tc, t2, err2, depth + 1)
    return left + right


def _end_tangent(pts: np.ndarray, forward: bool, reach: int = 4) -> np.ndarray:
    """One-sided tangent at an end of an open run, averaged over ``reach`` points."""
    reach = max(1, min(reach, len(pts) - 1))
    if forward:
        return _unit(pts[reach] - pts[0])
    return _unit(pts[-1 - reach] - pts[-1])


def _smooth_open(q: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of an open run with both ends held fixed.

    The run is extended past each end by point reflection (2*end - p), which
    keeps a straight run exactly straight, so a side of a box is not bowed.
    """
    if sigma <= 0 or len(q) < 3:
        return q.copy()
    r = min(int(np.ceil(3 * sigma)), len(q) - 1)
    head = 2 * q[0] - q[r:0:-1]
    tail = 2 * q[-1] - q[-2:-r - 2:-1]
    ext = np.vstack([head, q, tail])
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = np.column_stack([np.convolve(ext[:, 0], k, mode="valid"),
                           np.convolve(ext[:, 1], k, mode="valid")])
    out[0], out[-1] = q[0], q[-1]
    return out


def _line_fit(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    c = p.mean(axis=0)
    _, s, vt = np.linalg.svd(p - c, full_matrices=False)
    return c, vt[0], float(s[1] / np.sqrt(len(p))) if len(s) > 1 else 0.0


def _refine_corner(pts: np.ndarray, ci: int, corners: list[int], n: int, spacing: float) -> np.ndarray:
    """Move a corner to where its two straight sides meet, when they are straight.

    Marching squares cuts a sharp corner off by up to half a pixel, and the
    corner detector picks a point on that cut. When both sides near the
    corner are straight lines, their intersection is the true corner.
    """
    near = max(2, int(round(2.0 / spacing)))
    far = max(near + 4, int(round(12.0 / spacing)))
    others = [c for c in corners if c != ci]
    if others:
        gap = min(min((ci - c) % n, (c - ci) % n) for c in others)
        far = min(far, gap - 1)
    if far - near < 4:
        return pts[ci]
    before = pts[(ci - np.arange(near, far)) % n]
    after = pts[(ci + np.arange(near, far)) % n]
    c1, d1, r1 = _line_fit(before)
    c2, d2, r2 = _line_fit(after)
    if max(r1, r2) > 0.25:  # a curved side: leave the corner where it was found
        return pts[ci]
    a = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
    if abs(np.linalg.det(a)) < 1e-3:
        return pts[ci]
    t = np.linalg.solve(a, c2 - c1)
    p = c1 + d1 * t[0]
    if np.linalg.norm(p - pts[ci]) > 2.0:
        return pts[ci]
    return p


def fit_closed(loop: np.ndarray, tolerance: float = 0.4, corner_angle: float = 60.0,
               spacing: float = 1.0, smoothing: float = 1.0) -> list[Knot]:
    """Fit one closed outline with cubic beziers; return its knots.

    ``tolerance`` is the largest allowed distance, in pixels, between the
    curve and the (resampled, lightly smoothed) outline. Corners sharper than
    ``corner_angle`` degrees become unlinked knots so they stay crisp.
    """
    pts = _resample(loop, spacing)
    window = max(2, int(round(2.0 / spacing)))
    corners = list(_corners(pts, window, corner_angle))
    err2 = tolerance * tolerance
    n = len(pts)
    sigma = smoothing / spacing
    curves: list[np.ndarray] = []
    smooth_flags: list[bool] = []
    if corners:
        refined = [_refine_corner(pts, c, corners, n, spacing) for c in corners]
        pts = pts.copy()
        for c, p in zip(corners, refined):
            pts[c] = p
    else:
        pts = _smooth(pts, sigma)
    if not corners:
        # Start at the point of highest turning so the seam lands on a bend.
        start = int(np.argmax(np.linalg.norm(
            np.roll(pts, -1, axis=0) - 2 * pts + np.roll(pts, 1, axis=0), axis=1)))
        run = np.vstack([np.roll(pts, -start, axis=0), np.roll(pts, -start, axis=0)[:1]])
        t = _unit(run[1] - run[-2])
        curves = _fit_cubic(run, t, -t, err2)
        smooth_flags = [True] * len(curves)
    else:
        for i, c0 in enumerate(corners):
            c1 = corners[(i + 1) % len(corners)]
            idx = np.arange(c0, c0 + ((c1 - c0) % n or n) + 1) % n
            run = _smooth_open(pts[idx], sigma)
            t1 = _end_tangent(run, True)
            t2 = _end_tangent(run, False)
            seg = _fit_cubic(run, t1, t2, err2)
            curves += seg
            # first knot of this run is a corner, inner joins are smooth
            smooth_flags += [False] + [True] * (len(seg) - 1)
    knots: list[Knot] = []
    m = len(curves)
    for i in range(m):
        prev = curves[i - 1]
        cur = curves[i]
        knots.append(Knot(
            into=(float(prev[2][0]), float(prev[2][1])),
            anchor=(float(cur[0][0]), float(cur[0][1])),
            out=(float(cur[1][0]), float(cur[1][1])),
            smooth=smooth_flags[i],
        ))
    return knots


def trace_matte(matte: np.ndarray, level: float = 0.5, tolerance: float = 0.4,
                corner_angle: float = 60.0, min_area: float | None = None) -> list[Subpath]:
    """Matte -> list of closed bezier subpaths, holes marked and oriented.

    Outlines whose area is below ``min_area`` square pixels are dropped as
    speckle (default 4 px, so the small gaps in a chain stay). Outer outlines run
    clockwise on screen and holes anticlockwise, so the result fills the
    same under the even-odd rule (Photoshop's) and the non-zero rule.
    """
    h, w = matte.shape
    if min_area is None:
        min_area = 4.0
    loops = [lp for lp in matte_contours(matte, level) if abs(signed_area(lp)) >= min_area]
    out: list[Subpath] = []
    for i, lp in enumerate(loops):
        probe = tuple(lp[0])
        depth = sum(point_in_polygon(probe, other) for j, other in enumerate(loops) if j != i)
        hole = depth % 2 == 1
        # In y-down coordinates a positive shoelace area is clockwise on screen.
        cw = signed_area(lp) > 0
        if cw == hole:
            lp = lp[::-1].copy()
        out.append(Subpath(knots=fit_closed(lp, tolerance, corner_angle), hole=hole))
    return out


# ---------------------------------------------------------------- sampling


def flatten(sub: Subpath, per_segment: int = 24) -> np.ndarray:
    """Points along a closed subpath, ``per_segment`` per bezier."""
    pts = []
    t = np.linspace(0.0, 1.0, per_segment, endpoint=False)
    ks = sub.knots
    for i, k in enumerate(ks):
        nk = ks[(i + 1) % len(ks)]
        ctrl = np.array([k.anchor, k.out, nk.into, nk.anchor], dtype=np.float64)
        pts.append(_bez(ctrl, t))
    return np.vstack(pts)
