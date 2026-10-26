"""psd-cutout command line."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .deliver import make_deliverables


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="psd-cutout",
        description="Photo + matte -> layered PSD and TIFF/JPEG with a Photoshop clipping path.")
    ap.add_argument("photo", help="the original photo")
    ap.add_argument("matte", help="greyscale matte (white = product) or an RGBA cutout")
    ap.add_argument("-o", "--out-dir", default=".", help="output folder (default: here)")
    ap.add_argument("--stem", help="output file name without extension (default: photo name)")
    ap.add_argument("-f", "--formats", default="psd,tif,jpg",
                    help="comma list from psd,tif,jpg (default: all three)")
    ap.add_argument("--background", default="#ffffff", help="background layer colour, #rrggbb")
    ap.add_argument("--shadow", action="store_true", help="add a soft drop-shadow layer")
    ap.add_argument("--tolerance", type=float, default=0.4,
                    help="largest curve-to-outline distance when fitting, px (default 0.4)")
    ap.add_argument("--corner-angle", type=float, default=60.0,
                    help="turns sharper than this, in degrees, become corners (default 60)")
    ap.add_argument("--path-name", default="Clipping path")
    ap.add_argument("--flatness", type=float, default=0.2,
                    help="clipping path flatness in device pixels, 0.2-100 (default 0.2)")
    ap.add_argument("--dpi", type=float, help="resolution to record (default: the photo's, else 300)")
    ap.add_argument("--flat-source", choices=("photo", "composite"), default="photo",
                    help="what TIFF/JPEG show under the path (default: the untouched photo)")
    ap.add_argument("--max-edge-px", type=float,
                    help="refuse when the path strays further than this from the matte edge")
    a = ap.parse_args(argv)
    stem = a.stem or os.path.splitext(os.path.basename(a.photo))[0]
    try:
        r = make_deliverables(
            a.photo, a.matte, a.out_dir, stem,
            formats=tuple(f.strip() for f in a.formats.split(",") if f.strip()),
            background=a.background, shadow=a.shadow, tolerance=a.tolerance,
            corner_angle=a.corner_angle, path_name=a.path_name, flatness=a.flatness,
            dpi=a.dpi, flat_source=a.flat_source, max_edge_px=a.max_edge_px)
    except (ValueError, OSError) as exc:
        print(f"psd-cutout: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"files": r.files, "subpaths": r.subpaths, "holes": r.holes,
                      "knots": r.knots, "edge_error_px": r.edge, "area_iou": round(r.iou, 5),
                      "clipping_path": r.path_name}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
