# psd-cutout

[![CI](https://github.com/N-Graves/psd-cutout/actions/workflows/ci.yml/badge.svg)](https://github.com/N-Graves/psd-cutout/actions/workflows/ci.yml)

Turn a photo and a matte into the files a print or e-commerce client expects
from a background-removal job, without Photoshop:

- a **layered PSD**: `Original photo` (hidden), `Background`, an optional
  soft `Shadow`, and `Product` with a real **layer mask** equal to the matte,
  soft edges kept, so the client can refine the cutout themselves;
- a **TIFF** and a **JPEG** carrying a real **Photoshop clipping path**: the
  outline traced as smooth bezier curves, saved as a Photoshop path *and*
  marked as the clipping path, so InDesign, Photoshop and print RIPs cut the
  product out of the untouched photo.

```
pip install git+https://github.com/N-Graves/psd-cutout   # numpy and Pillow only; not on PyPI yet
psd-cutout photo.jpg matte.png -o out/ --shadow
```

The PSD also carries the path and the clipping-path marker.

## Quick start

Needs Python 3.10 or newer. Not on PyPI yet, so install from GitHub:

```bash
pip install git+https://github.com/N-Graves/psd-cutout.git
psd-cutout photo.jpg matte.png -o out --shadow
```

That writes `out/photo.psd`, `out/photo.tif` and `out/photo.jpg`. `psd-cutout --help` lists every option (formats, background colour, path tolerance, DPI and more). The Python API is shown below.

## Why

Clipping paths are a staple of product photography, and the open-source
tools stop short of them:

- Tracers (potrace and its wrappers) produce SVG, not Photoshop paths.
- GIMP 3 can trace a selection to a path, and its **PSD** export can mark a
  clipping path. Its TIFF and JPEG exports cannot, and it needs a desktop
  install. psd-cutout is a library you can call from a script or a server.
- No open-source library we could find writes the clipping-path marker
  (image resource 2999) into TIFF or JPEG. The commercial route is
  Photoshop or a paid SDK.

## What it does

1. **Trace.** Marching squares on the matte at 50% coverage. A soft matte
   gives sub-pixel edge positions for free. Outlines below 4 px² are dropped
   as speckle; small gaps, like those between chain links, are kept as holes.
2. **Fit.** Cubic beziers by Schneider's algorithm (Graphics Gems, 1990),
   with two additions that matter for product edges:
   - turns sharper than 60° become corner knots, snapped to where their two
     straight sides meet;
   - every curve is checked in both directions against the outline, so a
     curve cannot loop or bulge between the points it fits.
3. **Write.** Photoshop path records, resource 2999 and resolution info, in
   a small PSD writer of its own (RLE-compressed, with a flattened
   composite), in TIFF tag 34377, and in JPEG APP13. APP13 is split across
   segments when the resources are larger than 64 KB.

Outer outlines run clockwise and holes anticlockwise, so the path fills the
same under even-odd and non-zero rules.

## Accuracy

Edge error is measured independently of the tracer: at points along the
finished curves, the matte is sampled along the curve normal and the
distance to its 50% edge is found. Default `--tolerance 0.4`:

| matte (1024 px unless noted) | knots | mean px | p95 px | max px |
|---|---|---|---|---|
| anti-aliased disc, r = 100 | 8 | 0.07 | 0.17 | 0.35 |
| mug with handle (hole) | 49 | 0.12 | 0.33 | 0.45 |
| trainer | 72 | 0.14 | 0.36 | 0.58 |
| candle | 43 | 0.12 | 0.34 | 0.48 |
| chain, 12 links + 3 px wire (1024x400) | 209 | 0.13 | 0.35 | 0.64 |

A lower tolerance gives more knots and a tighter fit; `0.2` roughly doubles
the knot count and halves the error. Area overlap (IoU) is reported too, but
it is a poor measure for thin shapes: half a pixel either side of an 8 px
chain band is a large share of its area.

## Python

```python
from psd_cutout import make_deliverables

r = make_deliverables("photo.jpg", "matte.png", "out", "mug",
                      formats=("psd", "tif", "jpg"), shadow=True)
r.files    # {'psd': 'out/mug.psd', 'tif': 'out/mug.tif', 'jpg': 'out/mug.jpg'}
r.edge     # {'mean_px': ..., 'p95_px': ..., 'max_px': ..., 'samples': ...}
```

The matte may be greyscale (white = product), an RGB image of a greyscale
matte, or an RGBA cutout. `flat_source="composite"` puts the product on the
background colour in the TIFF/JPEG instead of the untouched photo.

## Verification

The tests do not trust the writer. Every file is read back by something
else:

- **psd-tools 1.26** parses the PSD, its layers, masks and composite, and
  the 8BIM blocks from all three formats. Its vector-path parser decodes our
  path records, and the test checks every knot against the fit.
- **ImageMagick** decodes the clipping path from the TIFF and the JPEG on
  its own and renders it. The rendered shape must match the matte (IoU
  ≥ 0.99).
- **GIMP 3.2.4** (optional, `PSDC_GIMP=1`) opens the PSD and reports the
  layers, mask, hidden state, path, clipping-path name and flatness.
- Golden bytes pin resource 2999, the path records and a tiny PSD.
- `scripts/prove_guards.py` disables each of 20 guards in turn and checks
  that a test fails each time.

```
pip install -e '.[test]'
pytest
python scripts/prove_guards.py
```

**Not tested: Adobe Photoshop and InDesign themselves.** None was
available. Everything else was checked against the spec and the three
independent readers above.

## Format notes

These are the details that are easy to get wrong.

- **Path records** (resources 2000-2997) are 26 bytes each:
  - a fill-rule record, then an initial-fill record;
  - per subpath, a length record, then the knots;
  - each knot has incoming control, anchor and outgoing control as
    (vertical, horizontal) signed 8.24 fractions of the image size;
  - smooth knots are type 1 (linked), corners type 2 (unlinked).
- **Resource 2999** holds a Pascal string naming the path, **unpadded** inside
  the data. Then come a 4-byte 16.16 flatness in device pixels (0.2-100) and a
  2-byte fill rule (we write 1, even-odd; Photoshop ignores it). The 8BIM block
  pads to an even length outside the data.
- GIMP 3.2.4's own PSD export wrote `00 33 33 33` for a flatness of 0.2, and
  its own reader would read that back as 51.2. The current GIMP source and
  this library both write `00 00 33 33`.

## Limits

- 8-bit RGB only: no CMYK, no 16-bit.
- Every layer covers the whole canvas.
- One path per file.
- Images are limited to PSD's 30000 px per side; PSB is not written.
- The PSD writer is minimal by design. It writes no ICC profile, no
  thumbnail and no layer groups.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report a problem or send a change, and [SECURITY.md](SECURITY.md) for reporting a vulnerability privately. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Licence

MIT.
