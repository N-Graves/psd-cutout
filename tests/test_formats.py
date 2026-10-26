"""Every file is read back by something other than this library.

psd-tools 1.26 parses the PSD, its layers and masks, and the 8BIM resource
blocks; its vector-path parser decodes our path records. ImageMagick (if
installed) decodes the clipping path from TIFF and JPEG on its own and
renders it, so the path is checked against the matte by a second renderer.
"""

import io
import shutil
import struct
import subprocess

import numpy as np
import pytest
from PIL import Image
from psd_tools import PSDImage
from psd_tools.psd.image_resources import ImageResources
from psd_tools.psd.vector import Path as PsdPath

from psd_cutout import load_matte, make_deliverables, trace_matte
from psd_cutout import embed, psd, resources
from psd_cutout.trace import Knot, Subpath

from .conftest import ring_matte

HAVE_IM = shutil.which("identify") is not None and shutil.which("convert") is not None


# ------------------------------------------------------------ golden bytes


def test_clipping_path_resource_golden_bytes():
    data = resources.clipping_path_data("Clipping path", 0.2)
    # Pascal name, NOT padded inside the data; 16.16 flatness; fill rule 1.
    assert data.hex() == "0d" + b"Clipping path".hex() + "00003333" + "0001"
    odd = resources.clipping_path_data("Path 1", 4.0)
    assert odd.hex() == "06" + b"Path 1".hex() + "00040000" + "0001"
    blk = resources.resource_block(2999, odd)
    assert len(blk) % 2 == 0 and blk.endswith(b"\x00\x01\x00")  # padded outside the data
    assert struct.unpack(">I", blk[8:12])[0] == len(odd)


def test_path_record_golden_bytes():
    sub = Subpath([Knot(into=(50, 25), anchor=(25, 12.5), out=(0, 0), smooth=True),
                   Knot(into=(100, 50), anchor=(75, 37.5), out=(50, 25), smooth=False)])
    data = resources.path_data([sub], 100, 50)
    recs = [data[i:i + 26].hex() for i in range(0, len(data), 26)]
    assert recs[0] == "0006" + "00" * 24                      # path fill rule record
    assert recs[1] == "0008" + "0000" + "00" * 22             # initial fill: empty
    assert recs[2] == "0000" + "0002" + "00" * 22             # closed subpath of 2 knots
    q, h, t = "00400000", "00800000", "00c00000"              # 0.25, 0.5, 0.75 in 8.24
    assert recs[3] == "0001" + h + h + q + q + "00000000" * 2  # linked knot, (y, x) pairs
    assert recs[4] == "0002" + "01000000" * 2 + t + t + h + h  # unlinked knot


def test_guards_on_resource_values():
    with pytest.raises(ValueError):
        resources.clipping_path_data("p", 0.1)
    with pytest.raises(ValueError):
        resources.clipping_path_data("p", 101)
    far = Subpath([Knot((0, 0), (1000, 0), (0, 0), True)] * 3)
    with pytest.raises(ValueError):
        resources.path_data([far], 4, 4)  # x = 250 * width is outside 8.24


# ------------------------------------------------------------ PackBits


def _unpack(data: bytes, n: int) -> bytes:
    return Image.frombytes("L", (n, 1), data, "packbits", "L").tobytes()


@pytest.mark.parametrize("seed", range(6))
def test_packbits_roundtrip_against_pillow(seed):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(40):
        if rng.random() < 0.5:
            parts.append(np.full(int(rng.integers(1, 300)), rng.integers(0, 256), np.uint8))
        else:
            parts.append(rng.integers(0, 256, int(rng.integers(1, 300))).astype(np.uint8))
    row = np.concatenate(parts)
    packed = psd.packbits_row(row)
    assert _unpack(packed, len(row)) == row.tobytes()


def test_packbits_long_runs_and_literals():
    for row in (np.zeros(1000, np.uint8), np.arange(1000, dtype=np.uint16).astype(np.uint8),
                np.array([5], np.uint8), np.array([1, 1], np.uint8)):
        assert _unpack(psd.packbits_row(row), len(row)) == row.tobytes()


# ------------------------------------------------------------ PSD


def _path_resources(res):
    out = {}
    for key in res.keys():
        if 2000 <= int(key) <= 2997:
            out[res[key].name] = PsdPath.frombytes(res[key].data)
    return out


def _check_path_matches(subs, path, w, h):
    got = [s for s in path if hasattr(s, "is_closed")]
    assert [len(s) for s in got] == [len(s.knots) for s in subs]
    assert all(s.is_closed() for s in got)
    for mine, theirs in zip(subs, got):
        for k, t in zip(mine.knots, theirs):
            for ours, (y, x) in ((k.into, t.preceding), (k.anchor, t.anchor), (k.out, t.leaving)):
                assert abs(x * w - ours[0]) < 1e-3 and abs(y * h - ours[1]) < 1e-3


@pytest.mark.parametrize("shadow", [False, True])
def test_layered_psd_read_back_by_psd_tools(tmp_path, mug_like, shadow):
    pp, mp, m, photo = mug_like
    r = make_deliverables(pp, mp, str(tmp_path), "out", formats=("psd",), shadow=shadow,
                          background="#f0e0d0")
    doc = PSDImage.open(r.files["psd"])
    h, w = m.shape
    assert (doc.width, doc.height) == (w, h)
    names = [lay.name for lay in doc]
    expect = ["Original photo", "Background"] + (["Shadow"] if shadow else []) + ["Product"]
    assert names == expect  # bottom to top
    vis = {lay.name: lay.visible for lay in doc}
    assert vis["Original photo"] is False and vis["Product"] is True
    prod = [lay for lay in doc if lay.name == "Product"][0]
    assert prod.mask is not None
    mask = np.asarray(prod.mask.topil())
    assert np.array_equal(mask, np.round(m * 255).astype(np.uint8))  # soft edges kept, exactly
    assert np.array_equal(np.asarray(prod.topil().convert("RGB")), photo)
    bg = [lay for lay in doc if lay.name == "Background"][0]
    assert np.all(np.asarray(bg.topil().convert("RGB")) == (240, 224, 208))
    orig = [lay for lay in doc if lay.name == "Original photo"][0]
    assert np.array_equal(np.asarray(orig.topil().convert("RGB")), photo)
    if shadow:
        sh = [lay for lay in doc if lay.name == "Shadow"][0]
        assert np.asarray(sh.topil())[:, :, 3].max() > 0
    # The flattened composite the file carries: product over background.
    comp = np.asarray(doc.topil().convert("RGB")).astype(int)
    far = comp[5, 5]
    assert tuple(far) == (240, 224, 208)
    ys, xs = np.nonzero(m > 0.99)
    assert np.abs(comp[ys, xs] - photo[ys, xs]).max() <= 1
    # Clipping path: 2999 names a path resource that exists and decodes.
    res = doc.image_resources
    clip_name = res[2999].data.value
    paths = _path_resources(res)
    assert clip_name in paths
    _check_path_matches(trace_matte(load_matte(mp)), paths[clip_name], w, h)


def test_psd_composites_the_same_as_its_layers(tmp_path, mug_like):
    pp, mp, m, photo = mug_like
    r = make_deliverables(pp, mp, str(tmp_path), "out", formats=("psd",))
    doc = PSDImage.open(r.files["psd"])
    from_layers = np.asarray(doc.composite(force=True).convert("RGB")).astype(int)
    stored = np.asarray(doc.topil().convert("RGB")).astype(int)
    assert np.abs(from_layers - stored).max() <= 2


def test_psd_golden_file(tmp_path):
    """A tiny PSD, byte for byte. Change it only on purpose."""
    rgb = np.zeros((4, 6, 3), np.uint8)
    rgb[:, :, 0] = np.arange(6) * 40
    rgb[:, :, 1] = 200
    mask = np.zeros((4, 6), np.uint8)
    mask[1:3, 2:5] = 255
    mask[1, 1] = 128
    sub = Subpath([Knot((1, 1), (1, 1), (1, 1), False), Knot((5, 1), (5, 1), (5, 1), False),
                   Knot((5, 3), (5, 3), (5, 3), False), Knot((1, 3), (1, 3), (1, 3), False)])
    blocks = resources.build_resources([sub], 6, 4, dpi=300)
    layers = [psd.Layer("Background", np.full((4, 6, 3), 255, np.uint8)),
              psd.Layer("Product", rgb, mask=mask)]
    out = tmp_path / "tiny.psd"
    psd.write_psd(str(out), 6, 4, layers, rgb, blocks)
    golden = (__import__("pathlib").Path(__file__).parent / "golden" / "tiny.psd").read_bytes()
    assert out.read_bytes() == golden


def test_psd_guards(tmp_path):
    rgb = np.zeros((4, 6, 3), np.uint8)
    with pytest.raises(ValueError):
        psd.write_psd(str(tmp_path / "x.psd"), 6, 4, [psd.Layer("a", rgb[:, :5])], rgb, [])
    with pytest.raises(ValueError):
        psd.write_psd(str(tmp_path / "x.psd"), 6, 4,
                      [psd.Layer("a", rgb, mask=np.zeros((3, 6), np.uint8))], rgb, [])


# ------------------------------------------------------------ TIFF / JPEG


def _resources_from_jpeg(path):
    data = open(path, "rb").read()
    pos, out, segs = 2, b"", 0
    while data[pos] == 0xFF and data[pos + 1] != 0xDA:
        ln = struct.unpack(">H", data[pos + 2:pos + 4])[0]
        seg = data[pos + 4:pos + 2 + ln]
        if data[pos + 1] == 0xED and seg.startswith(b"Photoshop 3.0\0"):
            out += seg[14:]
            segs += 1
        pos += 2 + ln
    return out, segs


def _parse(raw):
    return ImageResources.frombytes(struct.pack(">I", len(raw)) + raw)


@pytest.mark.parametrize("fmt", ["tif", "jpg"])
def test_flat_files_carry_the_clipping_path(tmp_path, mug_like, fmt):
    pp, mp, m, photo = mug_like
    r = make_deliverables(pp, mp, str(tmp_path), "out", formats=(fmt,))
    path = r.files[fmt]
    im = Image.open(path)
    assert im.size == (m.shape[1], m.shape[0])
    if fmt == "tif":
        raw = bytes(im.tag_v2[embed.TIFF_PHOTOSHOP_TAG])
        # libtiff declares tag 34377 as BYTE (type 1), which is what Photoshop writes.
        assert im.tag_v2.tagtype[embed.TIFF_PHOTOSHOP_TAG] == 1
        assert np.array_equal(np.asarray(im.convert("RGB")), photo)  # untouched photo
    else:
        raw, segs = _resources_from_jpeg(path)
        assert segs == 1
        im.load()  # still a valid JPEG
    res = _parse(raw)
    clip = res[2999].data.value
    paths = _path_resources(res)
    assert clip == "Clipping path" and clip in paths
    _check_path_matches(trace_matte(load_matte(mp)), paths[clip], m.shape[1], m.shape[0])


@pytest.mark.skipif(not HAVE_IM, reason="ImageMagick not installed")
@pytest.mark.parametrize("fmt", ["tif", "jpg"])
def test_imagemagick_renders_the_path_onto_the_matte(tmp_path, mug_like, fmt):
    pp, mp, m, photo = mug_like
    r = make_deliverables(pp, mp, str(tmp_path), "out", formats=(fmt,))
    verbose = subprocess.run(["identify", "-verbose", r.files[fmt]], capture_output=True, text=True).stdout
    if fmt == "tif":
        assert "Clipping path:" in verbose
    svg = subprocess.run(["identify", "-format", "%[8BIM:1999,2998:#1]", r.files[fmt]],
                         capture_output=True, text=True, check=True).stdout
    assert svg.count("<path") == 1 and " M " in svg.replace("\n", " ")
    svg = svg.replace("fill:#000000", "fill:#ffffff")
    (tmp_path / "p.svg").write_text(svg)
    out = tmp_path / "p.png"
    subprocess.run(["convert", "-background", "black", str(tmp_path / "p.svg"),
                    "-flatten", "-colorspace", "gray", str(out)], check=True)
    drawn = np.asarray(Image.open(out).convert("L")) >= 128
    truth = m >= 0.5
    iou = np.count_nonzero(drawn & truth) / np.count_nonzero(drawn | truth)
    assert iou >= 0.99, iou


def test_jpeg_splits_large_resources_across_app13_segments():
    big = Subpath([Knot((i % 100, 1), (i % 100, 2), (i % 100, 3), True) for i in range(1500)])
    blocks = resources.build_resources([big], 100, 100, path_name="Big")  # ~39 KB path
    blocks += [resources.resource_block(2001, resources.path_data([big], 100, 100), "Big 2")]
    assert sum(len(b) for b in blocks) > 65533
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, "JPEG")
    jpg = embed.insert_app13(buf.getvalue(), blocks)
    p = __import__("tempfile").mktemp(suffix=".jpg")
    open(p, "wb").write(jpg)
    raw, segs = _resources_from_jpeg(p)
    assert segs == 2
    assert raw == b"".join(blocks)
    Image.open(p).load()


def test_jpeg_refuses_one_resource_bigger_than_a_segment():
    huge = Subpath([Knot((1, 1), (1, 2), (1, 3), True)] * 2600)
    blk = resources.resource_block(2000, resources.path_data([huge], 10, 10), "Huge")
    with pytest.raises(ValueError):
        embed.app13_segments([blk])
