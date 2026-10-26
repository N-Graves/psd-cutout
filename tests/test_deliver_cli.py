import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from psd_cutout import load_matte, make_deliverables
from psd_cutout.cli import main

GIMP = os.path.expanduser("~/.local/opt/gimp3/squashfs-root/AppRun")


def test_cli_writes_all_three_and_reports_the_fit(tmp_path, mug_like, capsys):
    pp, mp, m, _ = mug_like
    assert main([str(pp), str(mp), "-o", str(tmp_path), "--stem", "ring", "--shadow"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out["files"]) == {"psd", "tif", "jpg"}
    for p in out["files"].values():
        assert os.path.getsize(p) > 0
    assert out["subpaths"] == 2 and out["holes"] == 1
    assert out["edge_error_px"]["max_px"] <= 0.75
    assert out["area_iou"] >= 0.99


def test_rgba_cutout_is_accepted_as_a_matte(tmp_path, mug_like):
    pp, mp, m, photo = mug_like
    rgba = np.dstack([photo, np.round(m * 255).astype(np.uint8)])
    cp = tmp_path / "cut.png"
    Image.fromarray(rgba, "RGBA").save(cp)
    assert np.array_equal(load_matte(cp), load_matte(mp))


@pytest.mark.parametrize("bad", ["size", "empty", "format", "flat_source", "colour"])
def test_bad_input_is_refused_with_a_reason(tmp_path, mug_like, bad):
    pp, mp, m, _ = mug_like
    kw = {}
    why = {"size": "photo is", "empty": "matte is empty", "format": "unknown formats",
           "flat_source": "flat_source", "colour": "colour"}[bad]
    if bad == "size":
        small = tmp_path / "small.png"
        Image.open(mp).resize((100, 100)).save(small)
        mp = small
    elif bad == "empty":
        blank = tmp_path / "blank.png"
        Image.new("L", (m.shape[1], m.shape[0]), 0).save(blank)
        mp = blank
    elif bad == "format":
        kw["formats"] = ("psd", "png")
    elif bad == "flat_source":
        kw["flat_source"] = "nothing"
    else:
        kw["background"] = "white"
    with pytest.raises(ValueError, match=why):
        make_deliverables(pp, mp, str(tmp_path), "x", **kw)


def test_cli_exit_code_on_refusal(tmp_path, mug_like, capsys):
    pp, mp, m, _ = mug_like
    assert main([str(pp), str(mp), "-o", str(tmp_path), "-f", "png"]) == 2
    assert "unknown formats" in capsys.readouterr().err


@pytest.mark.skipif(not os.path.exists(GIMP) or not os.environ.get("PSDC_GIMP"),
                    reason="set PSDC_GIMP=1 with GIMP 3 installed (slow, ~20 s)")
def test_gimp_reads_layers_mask_path_and_clipping_name(tmp_path, mug_like):
    pp, mp, m, _ = mug_like
    r = make_deliverables(pp, mp, str(tmp_path), "g", formats=("psd",), shadow=True)
    rep = tmp_path / "gimp.json"
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "gimp_crosscheck.py")
    env = dict(os.environ, PSDC_IN=r.files["psd"], PSDC_OUT=str(rep))
    subprocess.run([GIMP, "-i", "--quit", "--batch-interpreter=python-fu-eval", "-b",
                    f"exec(open({os.path.abspath(script)!r}).read())"],
                   env=env, capture_output=True, timeout=240)
    got = json.loads(rep.read_text())
    assert "error" not in got, got
    layers = {lay["name"]: lay for lay in got["layers"]}
    assert set(layers) == {"Original photo", "Background", "Shadow", "Product"}
    assert layers["Product"]["has_mask"] and not layers["Original photo"]["visible"]
    assert got["paths"] == [{"name": "Clipping path", "strokes": 2}]
    assert got["clipping_path_parasite"] == "Clipping path"
    assert abs(got["clipping_path_flatness"] - 0.2) < 1e-4


def test_a_path_too_far_from_the_matte_is_refused_before_writing(tmp_path, mug_like):
    pp, mp, m, _ = mug_like
    with pytest.raises(ValueError, match="from the matte"):
        make_deliverables(pp, mp, str(tmp_path / "o"), "x", max_edge_px=0.01)
    assert not (tmp_path / "o").exists()
    r = make_deliverables(pp, mp, str(tmp_path / "o"), "x", max_edge_px=1.0, formats=("jpg",))
    assert os.path.exists(r.files["jpg"])
