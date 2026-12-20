# Reproduction

Use the repository root as the working directory. All code runs locally. Network access is limited to the optional retrieval scripts when explicitly passed `--fetch` or the catalog discovery option. The end-user tools in `repair/propose.py` and `repair/viewer.py` need no network. They take local files. Use only inputs you trust and are allowed to process.

## 1. Run the checks

The reference environment had Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, tifffile 2024.8.30 and Pillow 11.3.0. Installation requires a compatible Python and system. No GPU or trained model is used. Run without Python optimization flags because the reproduction scripts include assertions.

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s repair -p 'test_*.py'
```

The frozen decision records cover only the evaluation code and inputs named in each manifest. The export and display code evolved separately. From the `repair` directory verify the SHA-256 lists, for example with `shasum -a 256 -c FIXED.sha256` and similarly for `ENCLOSED.sha256` and `FOOTPRINTS.sha256`.

## 2. Inspect a real opening

The [offline example](examples/reader.html) already contains ten cases in a single file. Save it locally and open in a browser. No file upload or response tracking occurs.

To generate a TIFXYZ review copy, obtain the public geometry and matching metadata. The following commands fetch approximately 57 MB of native coordinate planes plus small sidecars for the additional 54 charts. The [data license](DATA.md) applies.

```sh
python -B actual-coverage/geometry.py --fetch
python -B actual-coverage/sidecars.py --fetch
python -B actual-coverage/gaps.py
chart=actual-coverage/xyz/PHerc1447/20250702235910-auto_grown_20250702235910292
python -B repair/propose.py "$chart" --shape-zyx 24297 8343 8343 survey
python -B repair/propose.py "$chart" --shape-zyx 24297 8343 8343 propose 34 92
```

To inspect the original volume at this location, fetch the two PHerc1447 sample neighborhoods (24 raw chunks, about 50 MB). This identifies two candidate frames using the local chart and compares block hashes. Use a fresh output name for each run.

```sh
python -B repair/focus.py --fetch
python -B repair/viewer.py inspection.html --chart "$chart" --shape-zyx 24297 8343 8343 \
  --at 34 92 --crop focus/20250702235910-34-92.npz \
  --credit "Vesuvius Challenge, PHerc1447. CC BY-NC 4.0. Full citation in DATA.md"
python -B repair/propose.py "$chart" --shape-zyx 24297 8343 8343 \
  propose 34 92 --out suggested.tifxyz
```

This example has 11 missing positions inside a 4 × 4 box. The five measured interior nodes are preserved. Compare the copy with the matching volume in your usual TIFXYZ workflow. The file round trip is tested locally. We have no confirmation from a separate VC3D installation. This export only contains the coordinate channels, a minimal segment descriptor and a review record. Ancillary annotations, masks and derived area are not transferred.

## 3. Bring a local volume crop

Use a single 2-D float32 plane for each XYZ component, an exact (-1,-1,-1) missing sentinel and a matching `meta.json` with `format=tifxyz`, `type=seg`, scale near [0.05, 0.05] and correct native XYZ bounding box. The current implementation loads the chart into memory and limits it to 30 million nodes. Keep the input folder intact. For a TIFXYZ chart from a different scan, replace the dimensions with those in the matched native level-zero volume. Do not derive volume dimensions from the segment bounding box.

The reader accepts a NumPy archive with three arrays. Use the **same native voxel coordinate system** for both files. The chosen block must cover the whole three-node frame, its proposed surface and the three XY planes. Coordinate translation is the only supported transform.

```python
import numpy as np

# volume_zyx is a 3-D native uint8 CT block. Supply the global location
# of its first voxel and the native isotropic voxel pitch in micrometers.
np.savez_compressed(
    "local-crop.npz",
    ct_zyx=volume_zyx,
    origin_xyz=np.array([x0, y0, z0], dtype=np.int64),
    voxel_um=voxel_size_um,
)
```

For each available section, the reader cuts the triangles along a native constant-Z plane. The center plane and field are chosen by a linear fit to visible sites. The dotted guide bisects two observed ends, and signed distances along it use native voxels. The guide appears only when the visible ends define a valid line and every displayed trace intersects it once within range. The viewer recomputes the proposal in float64. Stored TIFFs use float32. The largest measured section difference across 904 line endpoints in 12 natural-gap views was 0.00255 voxel. Surface views use the NW–SE diagonal of each quad and trilinear intensity sampling, with one fixed 20–195 display window. The geometric error in the benchmark uses XYZ coordinates, independent of this display.

For exact, fully blank 3 × 3 or 5 × 5 squares, pass the size after the row and column to use the original enclosed fit. For the older strip experiment, pass the width plus `--mode columns` for 11 rows of missing columns or `--mode rows` for the transpose. Widths 2–5 only. The independent viewer handles small, enclosed openings. A successful geometry check always requires CT inspection.

## 4. Replay the experiments

First complete the three geometry commands at the start of step 2. The first comparison below needs no scan pixels. Each output directory must be new. Local full ledgers, including all losses, are produced as CSV.

```sh
python -B repair/footprint_benchmark.py shape-test
python -B additional/retrieve.py --fetch
python -B repair/holes_benchmark.py hole-fresh additional/meshes/PHerc0211 \
  additional/meshes/PHerc0306B additional/meshes/PHerc0343 additional/meshes/PHerc0814
```

Compare the two summary files with [footprints.csv](results/footprints.csv) and [squares.csv](results/squares.csv). Rounding can depend on the linear algebra library. The expected footprint run has 46 eligible charts, 20,859 patches and 137,650 hidden sites. Optional independent replay requires OpenCV in addition to the listed packages and runs from the root with `python -B shape-review/audit.py` after producing `shape-test`. It checks individual cases and uses a separate reconstruction of the objective and baselines. It uses the original input loaders to check real proposals.

The following commands retrieve three earlier charts, six small CT blocks and the two natural PHerc0139 gaps. They also reconstruct the example HTML from local inputs. Complete the focus retrieval above first.

```sh
python -B data/sample.py --fetch
python -B holes/actual.py --fetch
python -B repair/viewer.py rebuilt.html --examples
python -B repair/holes_benchmark.py hole-seen data/meshes/PHerc0139 \
  data/meshes/PHerc0009B data/meshes/PHerc0841
python -B repair/lattice.py data strip-check PHerc0009B PHerc0841
python -B repair/evaluate.py --negative --csv sites.csv data/PHerc*.npz
python -B repair/coverage_table.py sites.csv --out coverage.csv
```

Whole-suite source payload is roughly 230 MB, excluding retries and small metadata requests. Download once and drop `--fetch` to verify locally thereafter. The scripts check the pinned data. A source revision can stop the run. Keep the original version and report the discrepancy.
