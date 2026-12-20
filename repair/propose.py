"""Propose one small TIFXYZ repair in a new folder. Source files are read only.

Only use on known continuous surfaces. Nothing here can tell a tear from a
hole or prove that two anchors lie on the same winding. Inspect the CT.
"""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import find_objects, label

from crossing import controls, norm, screening
from enclosure import candidates, screen
from footprints import estimate
from sheet import fill

FORMAT = ("x.tif", "y.tif", "z.tif", "meta.json")
LIMIT = 30_000_000


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def signatures(source):
    return {name: digest(source / name) for name in FORMAT}


@dataclass
class Chart:
    folder: Path
    values: np.ndarray
    scale: list
    box: np.ndarray
    hashes: dict
    shape_zyx: tuple

    @property
    def pitch(self):
        return 1.0 / float(np.mean(self.scale))


@dataclass
class Suggestion:
    patch: np.ndarray
    proposal: np.ndarray
    comparison: np.ndarray
    target: tuple
    report: dict


def read_chart(folder, shape_zyx=None):
    folder = Path(folder).resolve(strict=True)
    for name in FORMAT:
        f = folder / name
        if f.is_symlink() or not f.is_file():
            raise ValueError(f"Expected a regular file for {name}")
    if any(
        f.name not in FORMAT and f.suffix.lower() in (".tif", ".tiff") for f in folder.iterdir()
    ):
        raise ValueError("Charts with masks or additional TIFF channels are not supported")
    if (folder / "review.json").exists():
        raise ValueError("Use an original input chart to keep estimated sites out of the frame")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or meta.get("type") != "seg" or meta.get("format") != "tifxyz":
        raise ValueError("Expected a TIFXYZ seg chart")
    scale = np.asarray(meta.get("scale"), float)
    if scale.shape != (2,) or not np.allclose(scale, 0.05, rtol=1.0e-5, atol=0):
        raise ValueError("Tested only on scale [0.05, 0.05], about 20 voxels per grid edge")
    box = np.asarray(meta.get("bbox"), float)
    if (
        box.shape != (2, 3)
        or not np.isfinite(box).all()
        or np.any(box[1] < box[0])
        or np.any(box < 0)
    ):
        raise ValueError("Expected a finite nonnegative XYZ bounding box")
    if shape_zyx is None:
        source = folder / "zarray.json"
        if not source.is_file():
            raise ValueError("Supply native --shape-zyx Z Y X or a matching level-0 zarray.json")
        shape_zyx = json.loads(source.read_text(encoding="utf-8"))["shape"]
    if (
        not isinstance(shape_zyx, (list, tuple))
        or len(shape_zyx) != 3
        or any(type(n) is not int or n <= 0 for n in shape_zyx)
    ):
        raise ValueError("Expected three positive integer native ZYX dimensions")
    hashes = signatures(folder)
    arr = None
    for i, axis in enumerate("xyz"):
        with tifffile.TiffFile(folder / f"{axis}.tif") as f:
            page = f.pages[0]
            if (
                len(f.pages) != 1
                or len(page.shape) != 2
                or page.dtype != np.float32
                or int(page.shape[0]) * int(page.shape[1]) > LIMIT
            ):
                raise ValueError(
                    "Use single-page 2-D float32 coordinates with at most 30M grid sites"
                )
            orient = page.tags.get("Orientation")
            if orient is not None and int(orient.value) != 1:
                raise ValueError("Expected top-left TIFF orientation")
            if arr is None:
                arr = np.empty(page.shape + (3,), dtype=np.float32)
            if page.shape != arr.shape[:2]:
                raise ValueError("Coordinate shapes differ")
            if page.compression == tifffile.COMPRESSION.LZW:
                with Image.open(folder / f"{axis}.tif") as fp:
                    plane = np.asarray(fp)
                    if plane.dtype != np.float32 or plane.shape != page.shape:
                        raise ValueError("Unexpected LZW decoding")
                    arr[..., i] = plane
            else:
                arr[..., i] = page.asarray()
    if hashes != signatures(folder):
        raise ValueError("Source changed while reading")
    # Validate row blocks to limit additional memory on large charts.
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for i in range(0, len(arr), 128):
        piece = arr[i : i + 128]
        missing = np.all(piece == -1, axis=-1)
        pts = piece[~missing]
        if not len(pts):
            continue
        if not np.isfinite(pts).all() or pts.min() < 0:
            raise ValueError("Use nonnegative XYZ, or (-1,-1,-1) for every absent node")
        lo = np.minimum(lo, pts.min(axis=0))
        hi = np.maximum(hi, pts.max(axis=0))
    actual = np.stack((lo, hi))
    if not np.allclose(actual, box, rtol=0, atol=0.01):
        raise ValueError("Source extent differs from meta.json bbox")
    if np.any(actual[1] >= np.asarray(shape_zyx[::-1])):
        raise ValueError("Recorded coordinates extend beyond the native volume")
    arr.flags.writeable = False
    return Chart(folder, arr, scale.tolist(), actual, hashes, tuple(shape_zyx))


def checks(values, shape):
    for name, item in values.items():
        if item.shape != shape or not np.isfinite(item).all():
            raise ValueError(f"Invalid {name} output")


def extract(chart, row, col, size, mode):
    if (
        mode == "shape"
        and isinstance(size, tuple)
        and len(size) == 2
        and min(size) >= 1
        and max(size) <= 5
    ):
        h, w = size
        pad_y = pad_x = 3
    elif mode == "hole" and size in (3, 5):
        h, w, pad_y, pad_x = size, size, 3, 3
    elif mode == "columns" and 2 <= size <= 5:
        h, w, pad_y, pad_x = 11, size, 0, 3
    elif mode == "rows" and 2 <= size <= 5:
        h, w, pad_y, pad_x = size, 11, 3, 0
    else:
        raise ValueError("Use a 3 or 5 square, or a strip 2 to 5 nodes wide and 11 nodes long")
    y0, x0 = row - pad_y, col - pad_x
    y1, x1 = row + h + pad_y, col + w + pad_x
    if y0 < 0 or x0 < 0 or y1 > len(chart.values) or x1 > chart.values.shape[1]:
        raise ValueError("Required measurement frame falls outside the chart")
    target = (slice(row, row + h), slice(col, col + w))
    patch = chart.values[y0:y1, x0:x1].astype(float)
    mask = np.zeros(patch.shape[:2], bool)
    mask[pad_y : pad_y + h, pad_x : pad_x + w] = True
    if mode == "shape":
        mask &= (patch == -1).all(-1)
    if not np.all(patch[mask] == -1):
        raise ValueError("Target contains existing coordinates. No replacement allowed")
    if not np.isfinite(patch[~mask]).all() or np.any(patch[~mask] < 0):
        raise ValueError("Incomplete measurement frame")
    patch[mask] = np.nan
    return patch, target, (h, w, 3)


def analyze(chart, row, col, size, mode="hole"):
    patch, target, shape = extract(chart, row, col, size, mode)
    step = chart.pitch
    missing = chart.values[target][..., 0] == -1
    if mode in ("hole", "shape"):
        if mode == "shape":
            options, _ = estimate(patch, missing, step)
        else:
            options = candidates(patch)
        checks(options, shape)
        # Screen the actual float32 candidate that would be written.
        options["sheet"] = options["sheet"].astype(np.float32).astype(float)
        reasons = screen(patch, options, step)
        proposed, other = options["sheet"], options["arc"]
    else:
        chart_rows = patch if mode == "columns" else patch.transpose(1, 0, 2)
        left, right = chart_rows[:, :3], chart_rows[:, -3:]
        proposed = fill(left, right, size).astype(np.float32).astype(float)
        other = controls(left, right, size)["arc"]
        checks({"sheet": proposed, "arc": other}, (11, size, 3))
        ok = screening(left, right, proposed, other, step)
        reasons = [] if ok.all() else ["One or more strip rows failed the geometry check"]
        if mode == "rows":
            proposed, other = proposed.transpose(1, 0, 2), other.transpose(1, 0, 2)
        # Protect both short ends, including where measurements outside
        # the solver's input happen to touch an end or a corner.
        if not boundary_ok(chart, target, proposed):
            reasons.append("A cell next to the strip would be stretched or folded")
    if np.any(proposed < chart.box[0]) or np.any(proposed > chart.box[1]):
        reasons.append("The proposal extends outside the measured XYZ bounds")
    measured = chart.values[target][~missing]
    if not np.array_equal(proposed[~missing], measured):
        raise ValueError("A proposed change would overwrite a measured point")
    delta = norm(proposed - other)[missing]
    record = {
        "status": "hold" if reasons else "inspect",
        "warning": "Inspect the scan before using any proposal. A tear or different winding can pass.",
        "algorithm": {
            "hole": "enclosed-v1",
            "shape": "footprint-v1",
            "rows": "strip-v1",
            "columns": "strip-v1",
        }[mode],
        "footprint": missing.astype(int).tolist(),
        "missing_sites": int(missing.sum()),
        "shape_zyx": list(chart.shape_zyx),
        "mode": mode,
        "row": row,
        "column": col,
        "height": shape[0],
        "width": shape[1],
        "max_distance_to_arc_voxels": float(delta.max()),
        "mean_distance_to_arc_voxels": float(delta.mean()),
        "reasons": reasons,
    }
    return Suggestion(patch, proposed, other, target, record)


def boundary_ok(chart, target, patch):
    ys, xs = target
    ys0, xs0 = max(0, ys.start - 1), max(0, xs.start - 1)
    u = chart.values[ys0 : ys.stop + 1, xs0 : xs.stop + 1].astype(float)
    hit = np.zeros(u.shape[:2], bool)
    hit[ys.start - ys0 : ys.stop - ys0, xs.start - xs0 : xs.stop - xs0] = True
    u[hit] = patch.reshape(-1, 3)
    valid = np.all(u >= 0, axis=-1)
    for swap in (False, True):
        is_valid = valid.T if swap else valid
        touches = hit.T if swap else hit
        grid = u.transpose(1, 0, 2) if swap else u
        keep = is_valid[1:] & is_valid[:-1] & (touches[1:] | touches[:-1])
        lengths = norm(np.diff(grid, axis=0))[keep] / chart.pitch
        if np.any((lengths < 0.8) | (lengths > 1.2)):
            return False
    complete = valid[1:, 1:] & valid[:-1, 1:] & valid[1:, :-1] & valid[:-1, :-1]
    corners = [q[complete] for q in (u[:-1, :-1], u[:-1, 1:], u[1:, 1:], u[1:, :-1])]
    normals = [
        np.cross(corners[(i + 1) % 4] - q, corners[i - 1] - q) for i, q in enumerate(corners)
    ]
    if np.any(norm(np.stack(normals)) < 0.4 * chart.pitch**2):
        return False
    for a, b in zip(normals[:2], normals[2:]):
        if np.any(np.sum(a * b, axis=-1) <= 0.5 * norm(a) * norm(b)):
            return False
    return True


def locations(chart):
    """Identify tight bounding rectangles. The upper-left point can be valid."""
    components, _ = label(chart.values[..., 0] == -1, structure=np.ones((3, 3), bool))
    for y, x in find_objects(components):
        h, w = y.stop - y.start, x.stop - x.start
        if (
            max(h, w) > 5
            or y.start < 3
            or y.stop + 3 > chart.values.shape[0]
            or x.start < 3
            or x.stop + 3 > chart.values.shape[1]
        ):
            continue
        yield y.start, x.start, (h, w)


def survey(chart):
    for row, col, size in locations(chart):
        try:
            yield analyze(chart, row, col, size, "shape").report
        except ValueError as ex:
            yield {
                "status": "hold",
                "row": row,
                "column": col,
                "height": size[0],
                "width": size[1],
                "reasons": [str(ex)],
            }


def find_shape(chart, row, col):
    matches = [s for r, c, s in locations(chart) if r == row and c == col]
    if len(matches) != 1:
        raise ValueError(
            "Choose the upper left bounding coordinate of a single small gap from survey"
        )
    return analyze(chart, row, col, matches[0], "shape")


def save(chart, option, folder):
    if option.report["status"] != "inspect":
        raise ValueError("No output generated for a flagged surface")
    folder = Path(folder).expanduser()
    if folder.is_symlink() or folder.exists():
        raise FileExistsError("Provide a new, empty destination name")
    output = folder.parent.resolve(strict=True) / folder.name
    if chart.folder == output or chart.folder in output.parents:
        raise ValueError("Choose a destination outside the input directory")
    r = option.report
    # Re-derive the patch to ensure it belongs to this chart and location.
    dim = r["height"] if r["mode"] == "rows" else r["width"]
    if r["mode"] == "shape":
        dim = (r["height"], r["width"])
    expected = analyze(chart, r["row"], r["column"], dim, r["mode"])
    if (
        expected.report != option.report
        or expected.target != option.target
        or not np.array_equal(expected.proposal, option.proposal)
        or not np.array_equal(expected.comparison, option.comparison)
    ):
        raise ValueError("Proposal changed during review")
    if signatures(chart.folder) != chart.hashes:
        raise ValueError("Source changed during review")
    y, x = option.target
    output.mkdir(exist_ok=False)
    out = {}
    for j, name in enumerate(FORMAT[:3]):
        plane = chart.values[..., j].copy()
        missing = plane[y, x] == -1
        plane[y, x][missing] = option.proposal[..., j][missing]
        with (output / name).open("xb") as f:
            tifffile.imwrite(f, plane, photometric="minisblack", metadata=None)
        written = tifffile.imread(output / name)
        if (
            written.dtype != np.float32
            or written.shape != plane.shape
            or not np.array_equal(written.view(np.uint32), plane.view(np.uint32))
        ):
            raise OSError(f"Output verification failed for {name}")
        out[name] = digest(output / name)
    if signatures(chart.folder) != chart.hashes:
        raise ValueError("Source changed during write. Discard the incomplete folder")
    report = dict(
        r,
        input_sha256=chart.hashes,
        output_sha256=out,
        restored_xyz=option.proposal.tolist(),
        baseline_xyz=option.comparison.tolist(),
    )
    with (output / "review.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    # Source bounding box is unchanged. A patch that could enlarge it was
    # rejected. Never carry stale area estimates or the original UUID over.
    metadata = {
        "type": "seg",
        "format": "tifxyz",
        "uuid": output.name,
        "scale": chart.scale,
        "bbox": chart.box.tolist(),
    }
    with (output / "meta.json").open("x", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, allow_nan=False)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("chart", type=Path)
    cli.add_argument(
        "--shape-zyx",
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        help="Native level-0 dimensions in ZYX order",
    )
    commands = cli.add_subparsers(dest="task", required=True)
    commands.add_parser(
        "survey", help="List small interior gaps and skip charts with invalid coordinates"
    )
    p = commands.add_parser("propose", help="Analyze one zero-based top-left location")
    p.add_argument("row", type=int)
    p.add_argument("column", type=int)
    p.add_argument(
        "size",
        type=int,
        nargs="?",
        help="Optional exact square side or strip width. Omit for auto-detected shapes",
    )
    p.add_argument("--mode", choices=["hole", "rows", "columns"], default="hole")
    p.add_argument("--out", type=Path, help="Write a separate TIFXYZ review copy if checks pass")
    a = cli.parse_args(argv)
    try:
        chart = read_chart(a.chart, a.shape_zyx)
        if a.task == "survey":
            print(json.dumps(list(survey(chart)), indent=2, allow_nan=False))
            return 0
        if a.size is None:
            if a.mode != "hole":
                raise ValueError("Strip width is required")
            option = find_shape(chart, a.row, a.column)
        else:
            option = analyze(chart, a.row, a.column, a.size, a.mode)
        print(json.dumps(option.report, indent=2, allow_nan=False))
        if option.report["status"] != "inspect":
            return 2
        if a.out is not None:
            save(chart, option, a.out)
        return 0
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError) as ex:
        print(f"Could not make a review copy. {ex}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
