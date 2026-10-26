"""Read a PSD/TIFF/JPEG back with psd-tools and print what a client would see.

Independent of the writer: psd-tools parses every structure itself.
"""

import io
import struct
import sys

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.psd.image_resources import ImageResources
from psd_tools.psd.vector import Path as PsdPath


def resources_from_tiff(path):
    im = Image.open(path)
    return bytes(im.tag_v2[34377])


def resources_from_jpeg(path):
    data = open(path, "rb").read()
    pos, out = 2, b""
    while pos < len(data) and data[pos] == 0xFF:
        marker = data[pos + 1]
        if marker == 0xDA:
            break
        ln = struct.unpack(">H", data[pos + 2:pos + 4])[0]
        seg = data[pos + 4:pos + 2 + ln]
        if marker == 0xED and seg.startswith(b"Photoshop 3.0\0"):
            out += seg[14:]
        pos += 2 + ln
    return out


def describe_resources(res):
    for key in res.keys():
        r = res[key]
        print(f"  resource {int(key)} name={r.name!r} type={type(r.data).__name__}")
        if 2000 <= int(key) <= 2997:
            path = PsdPath.frombytes(r.data)
            subs = [s for s in path if hasattr(s, "is_closed")]
            print(f"    records={len(r.data) // 26} subpaths={len(subs)} knots={[len(s) for s in subs]}"
                  f" closed={[s.is_closed() for s in subs]} operation={[s.operation for s in subs]}")
        if int(key) == 2999:
            print(f"    clipping path name = {r.data.value!r}")


def main(path):
    if path.lower().endswith(".psd"):
        psd = PSDImage.open(path)
        print(f"{path}: {psd.width}x{psd.height} mode={psd.color_mode} layers={len(psd)}")
        for lay in psd:
            m = lay.mask
            print(f"  layer {lay.name!r} visible={lay.visible} bbox={lay.bbox}"
                  f" mask={'yes ' + str(m.bbox) if m else 'no'}")
        describe_resources(psd.image_resources)
    else:
        raw = resources_from_tiff(path) if path.lower().endswith((".tif", ".tiff")) else resources_from_jpeg(path)
        res = ImageResources.frombytes(struct.pack(">I", len(raw)) + raw)
        print(f"{path}: {len(raw)} bytes of 8BIM resources")
        describe_resources(res)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
