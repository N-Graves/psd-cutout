"""Prove each guard is load-bearing: disable it, the named test must fail.

Each probe replaces one exact snippet (it must match exactly once, or the
probe aborts), runs the named tests, and restores the file byte for byte in
a ``finally``. A probe whose tests still pass is reported as DECORATIVE.

    .venv/bin/python scripts/prove_guards.py
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROBES = [
    ("hole reversed against its outline", "psd_cutout/trace.py",
     "        if cw == hole:\n", "        if False:\n",
     "test_ring_hole_is_marked_and_reversed"),
    ("corners are unlinked knots", "psd_cutout/trace.py",
     "smooth_flags += [False] + [True] * (len(seg) - 1)",
     "smooth_flags += [True] + [True] * (len(seg) - 1)",
     "test_square_corners_are_exact_and_unlinked"),
    ("corner snapped to where its sides meet", "psd_cutout/trace.py",
     "    if far - near < 4:\n        return pts[ci]\n",
     "    if True:\n        return pts[ci]\n",
     "test_square_corners_are_exact_and_unlinked"),
    ("curve must stay on the data", "psd_cutout/trace.py",
     "    return bool(np.max(dist2) <= limit)", "    return True",
     "test_chain_edges_within_tolerance or test_curve_that_loops"),
    ("speckle is dropped", "psd_cutout/trace.py",
     "        min_area = 4.0\n", "        min_area = 0.0\n",
     "test_speckle_dropped_but_small_gaps_kept"),
    ("2999 name is not padded inside the data", "psd_cutout/resources.py",
     "    return pascal(path_name) + _fixed_16_16(flatness)",
     "    return pascal(path_name, 2) + _fixed_16_16(flatness)",
     "test_clipping_path_resource_golden_bytes"),
    ("flatness range", "psd_cutout/resources.py",
     "    if not 0.2 <= flatness <= 100.0:", "    if False:",
     "test_guards_on_resource_values"),
    ("8.24 coordinate range", "psd_cutout/resources.py",
     "    if not -(1 << 31) <= n < (1 << 31):", "    if False:",
     "test_guards_on_resource_values"),
    ("knot type follows smooth/corner", "psd_cutout/resources.py",
     "sel = CLOSED_LINKED if k.smooth else CLOSED_UNLINKED",
     "sel = CLOSED_LINKED",
     "test_path_record_golden_bytes"),
    ("hidden layer flag", "psd_cutout/psd.py",
     "            flags |= 0x02  # bit 1 set = hidden",
     "            flags |= 0x00",
     "test_layered_psd_read_back_by_psd_tools"),
    ("layer mask channel written", "psd_cutout/psd.py",
     "            planes.append((-2, lay.mask))", "            pass",
     "test_layered_psd_read_back_by_psd_tools"),
    ("PackBits runs capped at 128", "psd_cutout/psd.py",
     "                m = min(128, left)", "                m = min(129, left)",
     "test_packbits_long_runs_and_literals"),
    ("PSD layer size checked", "psd_cutout/psd.py",
     "        if lay.rgb.shape != (height, width, 3):", "        if False:",
     "test_psd_guards"),
    ("APP13 split across segments", "psd_cutout/embed.py",
     "        if len(cur) + len(blk) > _APP13_MAX:", "        if False:",
     "test_jpeg_splits_large_resources_across_app13_segments"),
    ("APP13 single resource limit", "psd_cutout/embed.py",
     "        if len(blk) > _APP13_MAX:", "        if False:",
     "test_jpeg_refuses_one_resource_bigger_than_a_segment"),
    ("photo and matte sizes match", "psd_cutout/deliver.py",
     "    if rgb.shape[:2] != (h, w):", "    if False:",
     "test_bad_input_is_refused_with_a_reason and size"),
    ("empty matte refused", "psd_cutout/deliver.py",
     "    if not (m >= 0.5).any():", "    if False:",
     "test_bad_input_is_refused_with_a_reason and empty"),
    ("unknown formats refused", "psd_cutout/deliver.py",
     "    if unknown:", "    if False:",
     "test_bad_input_is_refused_with_a_reason and format"),
    ("edge limit refuses before writing", "psd_cutout/deliver.py",
     '    if max_edge_px is not None and res.edge["max_px"] > max_edge_px:', "    if False:",
     "test_a_path_too_far_from_the_matte"),
    ("RGBA alpha used as the matte", "psd_cutout/deliver.py",
     "        if a.min() != a.max():", "        if False:",
     "test_rgba_cutout_is_accepted_as_a_matte"),
]


def run(tests: str) -> bool:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "-x", "-k", tests, "tests"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=300)
    return r.returncode == 0


def main() -> int:
    if not run("test_"):
        print("BASELINE FAILS: fix the suite before proving guards")
        return 2
    bad = 0
    for name, rel, old, new, tests in PROBES:
        path = os.path.join(ROOT, rel)
        original = open(path, "rb").read()
        text = original.decode()
        count = text.count(old)
        if count != 1:
            print(f"ABORT  {name}: anchor matched {count} times in {rel}")
            bad += 1
            continue
        try:
            with open(path, "w") as fh:
                fh.write(text.replace(old, new))
            passed = run(tests)
        finally:
            with open(path, "wb") as fh:
                fh.write(original)
        print(f"{'DECORATIVE' if passed else 'red'}  {name}")
        bad += passed
    assert open(os.path.join(ROOT, "psd_cutout/trace.py")).read().count("if False:") == 0
    print("ALL GUARDS PROVEN" if not bad else f"{bad} guard(s) not proven")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
