"""The tracer and bezier fitter, measured against shapes with known edges."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from psd_cutout import edge_error, trace_matte
from psd_cutout.deliver import _bilinear, area_iou
from psd_cutout.trace import _stays_on_data, flatten, signed_area

from .conftest import chain_matte, disc_matte, ring_matte


def test_disc_fits_circle_with_few_knots():
    m = disc_matte()
    subs = trace_matte(m)
    assert len(subs) == 1 and not subs[0].hole
    assert len(subs[0].knots) <= 10
    assert all(k.smooth for k in subs[0].knots)
    pts = flatten(subs[0], per_segment=64)
    radial = np.abs(np.hypot(pts[:, 0] - 160.3, pts[:, 1] - 150.7) - 100.0)
    assert radial.max() <= 0.4, radial.max()


def test_square_corners_are_exact_and_unlinked():
    sq = np.zeros((200, 200), np.float32)
    sq[40:160, 50:170] = 1
    subs = trace_matte(sq)
    assert len(subs) == 1
    knots = subs[0].knots
    assert len(knots) == 4
    assert not any(k.smooth for k in knots)
    got = sorted((round(k.anchor[0], 2), round(k.anchor[1], 2)) for k in knots)
    assert got == [(50.0, 40.0), (50.0, 160.0), (170.0, 40.0), (170.0, 160.0)]
    assert area_iou(subs, sq) == 1.0


def test_ring_hole_is_marked_and_reversed():
    m = ring_matte()
    subs = trace_matte(m)
    assert len(subs) == 2
    holes = [s for s in subs if s.hole]
    outers = [s for s in subs if not s.hole]
    assert len(holes) == 1 and len(outers) == 1
    a_out = signed_area(flatten(outers[0]))
    a_in = signed_area(flatten(holes[0]))
    assert a_out > 0 > a_in  # clockwise outline, anticlockwise hole (y down)
    # Even-odd and non-zero agree only when the hole runs the other way:
    # here non-zero is drawn as "fill outer, then cut hole".
    w, h = 320, 300
    eo = Image.new("1", (w, h), 0)
    nz = Image.new("1", (w, h), 0)
    for s in subs:
        pts = [tuple(p) for p in flatten(s)]
        tmp = Image.new("1", (w, h), 0)
        ImageDraw.Draw(tmp).polygon(pts, fill=1)
        eo = Image.fromarray(np.asarray(eo) ^ np.asarray(tmp))
    ImageDraw.Draw(nz).polygon([tuple(p) for p in flatten(outers[0])], fill=1)
    ImageDraw.Draw(nz).polygon([tuple(p) for p in flatten(holes[0])], fill=0)
    assert np.array_equal(np.asarray(eo), np.asarray(nz))
    assert area_iou(subs, m) >= 0.99


def test_ring_edges_against_the_true_circles():
    m = ring_matte()
    for s in trace_matte(m):
        pts = flatten(s, per_segment=64)
        r = np.hypot(pts[:, 0] - 160.0, pts[:, 1] - 150.0)
        target = 50.0 if s.hole else 100.0
        assert np.abs(r - target).max() <= 0.4


def test_chain_edges_within_tolerance():
    """Jewellery-like: overlapping links (12 holes) and a 3 px wire."""
    m = chain_matte()
    subs = trace_matte(m)
    assert len(subs) == 14
    assert sum(s.hole for s in subs) == 12
    e = edge_error(subs, m)
    assert e["max_px"] <= 0.75, e
    assert e["p95_px"] <= 0.45, e
    # Second, independent measure: a signed distance field of the matte.
    inside = m >= 0.5
    # EDT measures to the nearest pixel centre of the other class; the edge
    # itself is half a pixel nearer, so shift each side by 0.5.
    sdf = np.where(inside, ndimage.distance_transform_edt(inside) - 0.5,
                   0.5 - ndimage.distance_transform_edt(~inside))
    for s in subs:
        pts = flatten(s, per_segment=16)
        d = _bilinear(sdf.astype(np.float64), pts[:, 0], pts[:, 1])
        assert np.abs(d).max() <= 1.0  # the EDT reference is itself only good to ~0.5 px


def test_curve_that_loops_off_the_data_is_rejected():
    d = np.column_stack([np.linspace(0, 10, 11), np.zeros(11)])
    good = np.array([[0, 0], [3.3, 0], [6.7, 0], [10, 0]], float)
    loop = np.array([[0, 0], [20, 8], [-10, 8], [10, 0]], float)
    assert _stays_on_data(good, d, 0.4 ** 2)
    assert not _stays_on_data(loop, d, 0.4 ** 2)


def test_speckle_dropped_but_small_gaps_kept():
    m = np.zeros((60, 60), np.float32)
    m[10:50, 10:50] = 1
    m[20:23, 20:23] = 0  # a 3x3 gap, like between chain links: keep
    m[55, 5] = 1  # a single stray pixel: drop
    subs = trace_matte(m)
    assert len(subs) == 2
    assert sum(s.hole for s in subs) == 1


def test_shape_touching_the_border_closes():
    m = np.zeros((50, 80), np.float32)
    m[:, :30] = 1
    subs = trace_matte(m)
    assert len(subs) == 1
    assert area_iou(subs, m) >= 0.999
