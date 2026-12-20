# Papyrus Gaps

A small CPU tool for people tracing papyrus through X-ray volumes. It proposes missing XYZ coordinates in an existing TIFXYZ surface. An annotator can follow the layer through a gap **before seeing either automated suggestion**.

**[Download the offline reader](https://raw.githubusercontent.com/yevmarusenko/papyrus-gaps/main/examples/reader.html)** · [Static gallery](GALLERY.md) · [Evidence and failure cases](RESULTS.md) · [Reproduce](REPRODUCE.md)

Save the HTML file and open it locally in a browser. No installation or account is required. Try the second case. Trace the gold edges, choose a crossing on the dotted guide and reveal the two methods. Switch to a neighboring slice or hide the lines to judge the underlying CT. Your mark stays in memory. You can leave the guide blank.

![Cross-section plus unwrapped surface for the same irregular 11-node gap on PHerc1447, before and after each reconstruction](figures/section-2.png)

*PHerc1447, segment 20250702235910. This is the largest disagreement that passed the geometry checks in a 54-chart survey. Existing coordinates inside the gap’s bounding box stay fixed. The two proposals differ by as much as 2.49 voxels. The missing positions are unknown.* [Source and image credits](DATA.md).

## What it does

A short row-by-row curve can miss the way a sheet bends across rows. This tool fits an entire local patch using all measured points in a three-node frame and every surviving point inside it. A small correction uses local edge lengths. A separate curve fit and geometric checks can stop a proposal before any output is written.

- The default path accepts a single connected opening up to five grid nodes in each direction, including L shapes and stair steps. Each intersected row and column must contain one missing interval.
- It reads a standard four-file surface with a nominal 20-voxel pitch. It rejects invalid measurements, stale extents, masks, unsupported secondary channels, weak geometry and missing borders.
- A successful export is a **separate review copy** with a new identifier and a record of exactly which points were proposed. The source remains unchanged. The program rereads the output planes and checks the float32 bits.
- A hole can be a genuine tear, an uncertain passage or a deliberate omission. Always inspect the volume and neighboring sections. Do not use this to automatically join windings, infer writing or fill an entire scroll.

## Local use

Tested with Python 3.9.6, NumPy, SciPy, tifffile and Pillow. Use a virtual environment with the [tested versions](requirements.txt) if compatible with your Python.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s repair -p 'test_*.py'
```

Start from a local chart and its matching level-zero volume dimensions in **Z Y X** order. Row and column are zero-based. Use the upper-left corner of the bounding rectangle reported by the survey. That point can itself be measured.

```sh
python repair/propose.py my-chart.tifxyz --shape-zyx 24297 8343 8343 survey
python repair/propose.py my-chart.tifxyz --shape-zyx 24297 8343 8343 propose 34 92
```

Those dimensions and coordinates are for the PHerc1447 example above. Substitute your own values. Alternatively place a copy of the matched level-zero `.zarray` metadata in the input folder as `zarray.json`. A `hold` result refuses export. An `inspect` result means the geometry permits a human review.

When the aligned CT crop is available, inspect it before making a review copy. See [the input schema and exact sample commands](REPRODUCE.md).

```sh
python repair/viewer.py check.html --chart my-chart.tifxyz --shape-zyx 24297 8343 8343 \
  --at 34 92 --crop local-crop.npz --credit "Your source and license"
python repair/propose.py my-chart.tifxyz --shape-zyx 24297 8343 8343 propose 34 92 \
  --out proposal.tifxyz
```

Output contains `x.tif`, `y.tif`, `z.tif`, `meta.json` and `review.json`. Use a new folder outside the input. An interrupted write can leave an incomplete output. Only use a copy after a successful exit. The program writes metadata last, omits stale derived area values and refuses to reuse its own estimates as measurements.

## How well does it predict recorded coordinates?

We used the footprints of actual holes to hide measured positions in 20,859 intact patches from 46 charts. Absolute error along the reference normal, averaged equally over five specimens, fell from **0.648 to 0.488 voxels** versus a two-direction circular Hermite formula. The smooth fit alone reached 0.499. The method improved 16,439 patches and worsened 4,420. The geometry check caught all 14 reversed gradients, but 23 large site errors still passed.

In the natural-gap survey, just 25 openings across six charts of one specimen met the review threshold. Those holes had no ground truth. We report them separately from the masking test.

![Masked comparison showing the same XY view and surface for both methods and the original hidden reference on PHerc0841](figures/section-7.png)

*PHerc0841, an artificial 5 × 5 mask. The surface method comes closer to the recorded positions, yet its geometry check still calls for a hold. The evaluation includes these cases.* [All results](RESULTS.md).

## Credits and scope

Yev Marusenko ([@yevmarusenko](https://github.com/yevmarusenko) · [@doctoryev](https://x.com/doctoryev)). OpenAI Codex agents assisted with design, implementation, tests, writing and independent numerical checks. This is an independent research submission to the [Vesuvius Challenge](https://scrollprize.org/prizes#progress-prizes). There is no claim of official scoring, adoption or recovered text.

Original code is [MIT licensed](LICENSE). The source data, derived views and measurements follow separate [data terms and credits](DATA.md), including CC BY-NC 4.0 for the supplied scientific examples. The circular baseline is an independent implementation of a core equation in [tifxyz-doctor](https://github.com/stephen-side/tifxyz-doctor/blob/9e431e55bbbcfa6d88897c293768fcf3e6b6dae4/tifxyz_doctor/heal.py#L121-L320). The comparison omits its direction-specific decisions and cleanup.
