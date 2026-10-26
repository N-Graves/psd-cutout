"""A small layered-PSD writer: RGB, 8 bits, layers with optional layer masks.

Written from the Adobe Photoshop File Formats Specification. It writes only
what a cutout deliverable needs, and writes it plainly: every layer covers
the whole canvas, channel data is RLE (PackBits) compressed, and the file
carries a flattened composite so readers that ignore layers still see the
finished image.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np



@dataclass
class Layer:
    name: str
    rgb: np.ndarray            # (H, W, 3) uint8
    alpha: np.ndarray | None = None   # (H, W) uint8 transparency, None = opaque
    mask: np.ndarray | None = None    # (H, W) uint8 layer mask, None = no mask
    visible: bool = True
    opacity: int = 255


# ---------------------------------------------------------------- PackBits


def packbits_row(row: np.ndarray) -> bytes:
    """PackBits-encode one row of bytes (Apple TN1023 / TIFF 6.0 sec. 9)."""
    a = np.asarray(row, dtype=np.uint8)
    n = len(a)
    if n == 0:
        return b""
    # Start of each run of equal bytes.
    change = np.nonzero(np.diff(a))[0] + 1
    starts = np.concatenate([[0], change])
    lengths = np.diff(np.concatenate([starts, [n]]))
    buf = a.tobytes()
    out = bytearray()
    lit_start = None

    def flush_literal(end: int) -> None:
        nonlocal lit_start
        s = lit_start
        while s < end:
            m = min(128, end - s)
            out.append(m - 1)
            out.extend(buf[s:s + m])
            s += m
        lit_start = None

    for s, ln in zip(starts.tolist(), lengths.tolist()):
        if ln >= 3:
            if lit_start is not None:
                flush_literal(s)
            v = buf[s]
            left = ln
            while left > 0:
                m = min(128, left)
                if m >= 2:
                    out.append(257 - m)  # == (1 - m) & 0xFF
                    out.append(v)
                else:
                    out += b"\0" + bytes([v])
                left -= m
        elif lit_start is None:
            lit_start = s
    if lit_start is not None:
        flush_literal(n)
    return bytes(out)


def rle_channel(plane: np.ndarray) -> tuple[bytes, bytes]:
    """Return (row byte counts, packed rows) for one channel plane."""
    rows = [packbits_row(r) for r in plane]
    counts = b"".join(struct.pack(">H", len(r)) for r in rows)
    return counts, b"".join(rows)


def _channel_data(plane: np.ndarray) -> bytes:
    counts, data = rle_channel(plane)
    return struct.pack(">H", 1) + counts + data


# ---------------------------------------------------------------- writer


def _pascal_padded(name: str, multiple: int) -> bytes:
    raw = name.encode("mac_roman", errors="replace")[:255]
    out = bytes([len(raw)]) + raw
    while len(out) % multiple:
        out += b"\0"
    return out


def _unicode_name_block(name: str) -> bytes:
    """Additional layer info 'luni': the layer name as UTF-16."""
    text = name.encode("utf-16-be")
    data = struct.pack(">I", len(name)) + text
    if len(data) % 4:
        data += b"\0" * (4 - len(data) % 4)
    return b"8BIMluni" + struct.pack(">I", len(data)) + data


def write_psd(path: str, width: int, height: int, layers: list[Layer],
              composite: np.ndarray, resources: list[bytes]) -> None:
    """Write a layered RGB PSD. ``layers`` are listed bottom first."""
    for lay in layers:
        if lay.rgb.shape != (height, width, 3):
            raise ValueError(f"layer {lay.name!r} is not {width}x{height} RGB")
        for plane, what in ((lay.alpha, "alpha"), (lay.mask, "mask")):
            if plane is not None and plane.shape != (height, width):
                raise ValueError(f"layer {lay.name!r} {what} is not {width}x{height}")
    if composite.shape != (height, width, 3):
        raise ValueError("composite must be the canvas size, RGB")
    if not (1 <= width <= 30000 and 1 <= height <= 30000):
        raise ValueError("PSD is limited to 30000 px per side")

    header = b"8BPS" + struct.pack(">H6xHIIHH", 1, 3, height, width, 8, 3)
    color_mode = struct.pack(">I", 0)
    res = b"".join(resources)
    image_resources = struct.pack(">I", len(res)) + res

    records = bytearray()
    channel_blobs = bytearray()
    for lay in layers:
        planes = []
        alpha = lay.alpha if lay.alpha is not None else np.full((height, width), 255, np.uint8)
        planes.append((-1, alpha))
        for i in range(3):
            planes.append((i, lay.rgb[:, :, i]))
        if lay.mask is not None:
            planes.append((-2, lay.mask))
        blobs = [_channel_data(np.ascontiguousarray(p, dtype=np.uint8)) for _, p in planes]

        rec = bytearray()
        rec += struct.pack(">iiii", 0, 0, height, width)
        rec += struct.pack(">H", len(planes))
        for (cid, _), blob in zip(planes, blobs):
            rec += struct.pack(">hI", cid, len(blob))
        flags = 0x08  # bit 3: bit 4 is meaningful (Photoshop 5+)
        if not lay.visible:
            flags |= 0x02  # bit 1 set = hidden
        rec += b"8BIMnorm" + struct.pack(">BBBB", lay.opacity, 0, flags, 0)

        extra = bytearray()
        if lay.mask is not None:
            # 20-byte layer mask data: rect, default colour, flags, 2 padding.
            extra += struct.pack(">I", 20) + struct.pack(">iiii", 0, 0, height, width)
            extra += struct.pack(">BB", 0, 0) + b"\0\0"
        else:
            extra += struct.pack(">I", 0)
        extra += struct.pack(">I", 0)  # no blending ranges
        extra += _pascal_padded(lay.name, 4)
        extra += _unicode_name_block(lay.name)
        rec += struct.pack(">I", len(extra)) + extra
        records += rec
        for blob in blobs:
            channel_blobs += blob

    layer_info = struct.pack(">h", len(layers)) + records + channel_blobs
    if len(layer_info) % 2:
        layer_info += b"\0"
    layer_info = struct.pack(">I", len(layer_info)) + layer_info
    global_mask = struct.pack(">I", 0)
    lmi = layer_info + global_mask
    layer_mask_section = struct.pack(">I", len(lmi)) + lmi

    # Composite: RLE, all row counts for every channel first, then the rows.
    counts, datas = [], []
    for i in range(3):
        c, d = rle_channel(np.ascontiguousarray(composite[:, :, i], dtype=np.uint8))
        counts.append(c)
        datas.append(d)
    image_data = struct.pack(">H", 1) + b"".join(counts) + b"".join(datas)

    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(color_mode)
        fh.write(image_resources)
        fh.write(layer_mask_section)
        fh.write(image_data)
