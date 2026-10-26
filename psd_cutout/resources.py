"""Photoshop image resources: paths, the clipping path marker, resolution.

Format references: Adobe Photoshop File Formats Specification, "Image
Resources Section" and "Path resource format". Everything is big-endian.

* A path resource (ID 2000-2997) is a list of 26-byte records. Each starts
  with a 2-byte selector. Points are pairs of signed 8.24 fixed-point
  numbers, vertical first, as fractions of the image height and width.
* Resource 2999 names the path that is the clipping path. Its data is a
  Pascal string (not padded), a 4-byte 16.16 fixed-point flatness in device
  pixels, and a 2-byte fill rule (Photoshop ignores it; we write 1, even-odd).
  The resource name and the data are padded to even lengths by the block
  wrapper, not inside the data.
"""

from __future__ import annotations

import struct

from .trace import Subpath

SIG = b"8BIM"
RES_RESOLUTION = 1005
RES_PATH_FIRST = 2000
RES_CLIPPING_PATH = 2999

# Path record selectors
CLOSED_LENGTH = 0
CLOSED_LINKED = 1
CLOSED_UNLINKED = 2
FILL_RULE = 6
CLIPBOARD = 7
INITIAL_FILL = 8


def pascal(name: str, pad_to: int = 1) -> bytes:
    raw = name.encode("mac_roman", errors="replace")[:255]
    out = bytes([len(raw)]) + raw
    while len(out) % pad_to:
        out += b"\0"
    return out


def resource_block(res_id: int, data: bytes, name: str = "") -> bytes:
    body = SIG + struct.pack(">H", res_id) + pascal(name, 2) + struct.pack(">I", len(data)) + data
    if len(data) % 2:
        body += b"\0"
    return body


def _fixed_8_24(v: float) -> bytes:
    n = int(round(v * (1 << 24)))
    if not -(1 << 31) <= n < (1 << 31):
        raise ValueError(f"path coordinate {v} is outside the 8.24 range")
    return struct.pack(">i", n)


def _point(xy: tuple[float, float], width: int, height: int) -> bytes:
    x, y = xy
    return _fixed_8_24(y / height) + _fixed_8_24(x / width)


def path_data(subpaths: list[Subpath], width: int, height: int) -> bytes:
    """Encode subpaths as a Photoshop path resource body."""
    recs = [struct.pack(">H", FILL_RULE) + b"\0" * 24]
    # Initial fill record: 0 = start with no pixels filled.
    recs.append(struct.pack(">HH", INITIAL_FILL, 0) + b"\0" * 22)
    for sub in subpaths:
        if not sub.closed:
            raise ValueError("only closed subpaths are supported")
        if len(sub.knots) > 0xFFFF:
            raise ValueError("too many knots in one subpath")
        recs.append(struct.pack(">HH", CLOSED_LENGTH, len(sub.knots)) + b"\0" * 22)
        for k in sub.knots:
            sel = CLOSED_LINKED if k.smooth else CLOSED_UNLINKED
            recs.append(struct.pack(">H", sel)
                        + _point(k.into, width, height)
                        + _point(k.anchor, width, height)
                        + _point(k.out, width, height))
    data = b"".join(recs)
    assert len(data) % 26 == 0
    return data


def _fixed_16_16(v: float) -> bytes:
    return struct.pack(">i", int(round(v * 65536)))


def clipping_path_data(path_name: str, flatness: float = 0.2) -> bytes:
    """Body of resource 2999: which path clips the image, and its flatness."""
    if not 0.2 <= flatness <= 100.0:
        raise ValueError("flatness must be between 0.2 and 100 device pixels")
    return pascal(path_name) + _fixed_16_16(flatness) + struct.pack(">H", 1)


def resolution_data(dpi: float) -> bytes:
    """Resource 1005 ResolutionInfo: dpi both ways, inches for display."""
    fixed = int(round(dpi * 65536))
    return struct.pack(">IHHIHH", fixed, 1, 1, fixed, 1, 1)


def build_resources(subpaths: list[Subpath], width: int, height: int, *,
                    path_name: str = "Clipping path", clipping: bool = True,
                    flatness: float = 0.2, dpi: float | None = 300.0) -> list[bytes]:
    """The 8BIM blocks for an image carrying one path, optionally the clipping path."""
    blocks = []
    if dpi:
        blocks.append(resource_block(RES_RESOLUTION, resolution_data(dpi)))
    blocks.append(resource_block(RES_PATH_FIRST, path_data(subpaths, width, height), path_name))
    if clipping:
        blocks.append(resource_block(RES_CLIPPING_PATH, clipping_path_data(path_name, flatness)))
    return blocks
