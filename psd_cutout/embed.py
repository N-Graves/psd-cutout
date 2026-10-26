"""Put Photoshop image resources (paths, the clipping path) into TIFF and JPEG.

* TIFF: tag 34377 (Photoshop, type BYTE) holds the 8BIM blocks as-is.
* JPEG: an APP13 segment holds ``Photoshop 3.0\\0`` followed by the 8BIM
  blocks. One segment holds at most 65533 bytes of payload; larger resource
  sets are split across consecutive APP13 segments, which Photoshop joins.
"""

from __future__ import annotations

import io
import struct

from PIL import Image, TiffImagePlugin

TIFF_PHOTOSHOP_TAG = 34377
APP13_HEADER = b"Photoshop 3.0\0"
_APP13_MAX = 65533 - len(APP13_HEADER)


def save_tiff(path: str, image: Image.Image, blocks: list[bytes], dpi: float = 300.0,
              compression: str = "tiff_lzw") -> None:
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    # Pillow types 34377 as BYTE (as libtiff and Photoshop do); a test pins it.
    ifd[TIFF_PHOTOSHOP_TAG] = b"".join(blocks)
    image.save(path, format="TIFF", tiffinfo=ifd, dpi=(dpi, dpi), compression=compression)


def app13_segments(blocks: list[bytes]) -> list[bytes]:
    segs: list[bytes] = []
    cur = b""
    for blk in blocks:
        if len(blk) > _APP13_MAX:
            raise ValueError("one image resource is too large for a JPEG APP13 segment; "
                             "use a larger tolerance (fewer path points) or TIFF/PSD")
        if len(cur) + len(blk) > _APP13_MAX:
            segs.append(cur)
            cur = b""
        cur += blk
    if cur:
        segs.append(cur)
    return [b"\xff\xed" + struct.pack(">H", len(APP13_HEADER) + len(s) + 2) + APP13_HEADER + s
            for s in segs]


def insert_app13(jpeg: bytes, blocks: list[bytes]) -> bytes:
    """Insert APP13 after the SOI and any APP0/APP1/APP2 segments."""
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    pos = 2
    while pos + 4 <= len(jpeg) and jpeg[pos] == 0xFF and 0xE0 <= jpeg[pos + 1] <= 0xE2:
        seg_len = struct.unpack(">H", jpeg[pos + 2:pos + 4])[0]
        pos += 2 + seg_len
    return jpeg[:pos] + b"".join(app13_segments(blocks)) + jpeg[pos:]


def save_jpeg(path: str, image: Image.Image, blocks: list[bytes], dpi: float = 300.0,
              quality: int = 95) -> None:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, dpi=(dpi, dpi),
                              subsampling=0, optimize=True)
    with open(path, "wb") as fh:
        fh.write(insert_app13(buf.getvalue(), blocks))
