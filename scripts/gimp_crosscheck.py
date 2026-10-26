"""Cross-check with GIMP 3 (run inside GIMP's python-fu-eval).

Usage (set PSDC_IN to our PSD and PSDC_OUT to a JSON report path; PSDC_REF,
optional, is where GIMP should write its own PSD with a clipping path for a
byte-level comparison of resource 2999):

    PSDC_IN=x.psd PSDC_OUT=r.json gimp -i --quit \
        --batch-interpreter=python-fu-eval -b "exec(open('gimp_crosscheck.py').read())"
"""

import json
import os

import gi

gi.require_version("Gimp", "3.0")
from gi.repository import Gimp, Gio  # noqa: E402

src = os.environ["PSDC_IN"]
report = {"file": src}
try:
    img = Gimp.file_load(Gimp.RunMode.NONINTERACTIVE, Gio.File.new_for_path(src))
    layers = []
    for lay in img.get_layers():
        mask = lay.get_mask()
        layers.append({"name": lay.get_name(), "visible": lay.get_visible(),
                       "has_mask": mask is not None, "width": lay.get_width(),
                       "height": lay.get_height()})
    report["layers"] = layers
    paths = img.get_paths() if hasattr(img, "get_paths") else img.get_vectors()
    report["paths"] = []
    for p in paths:
        strokes = p.get_strokes()
        report["paths"].append({"name": p.get_name(), "strokes": len(strokes)})
    para = img.get_parasite("psd-clipping-path")
    report["clipping_path_parasite"] = (bytes(b & 0xFF for b in para.get_data()).rstrip(b"\0").decode("latin-1")
                                        if para else None)
    fpara = img.get_parasite("psd-path-flatness")
    if fpara:
        import struct
        report["clipping_path_flatness"] = struct.unpack("=f", bytes(b & 0xFF for b in fpara.get_data())[:4])[0]
    ref = os.environ.get("PSDC_REF")
    if ref and paths:
        pdb = Gimp.get_pdb()
        proc = pdb.lookup_procedure("file-psd-export")
        cfg = proc.create_config()
        cfg.set_property("image", img)
        cfg.set_property("file", Gio.File.new_for_path(ref))
        cfg.set_property("clippingpath", True)
        cfg.set_property("clippingpathname", paths[0].get_name())
        cfg.set_property("clippingpathflatness", 0.2)
        res = proc.run(cfg)
        report["reference_export"] = str(res.index(0))
except Exception as exc:  # report, don't hang GIMP
    report["error"] = repr(exc)
with open(os.environ["PSDC_OUT"], "w") as fh:
    json.dump(report, fh, indent=2)
