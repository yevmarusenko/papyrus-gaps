"""Build an offline CT comparison from small raw numeric volumes.

No scan is uploaded. Flattened surfaces use the same triangular charts as
the XY overlays. Source and view coordinates are specified in native voxels.
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from crossing import dot, norm, normals
from footprints import estimate
from propose import find_shape, read_chart

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIDE = 192
SLICES = (-15, 0, 15)
CREDIT = (
    "Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, "
    "Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, "
    "Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker "
    "and W. Brent Seales. Vesuvius Challenge – CT Scans of Herculaneum Papyri. Vesuvius Challenge."
)


def numerics(arr):
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    return {"w": a.shape[1], "h": a.shape[0], "d": base64.b64encode(a.tobytes()).decode("ascii")}


def cross_lines(points, missing, plane):
    known = []
    affected = []
    for y in range(len(points) - 1):
        for x in range(points.shape[1] - 1):
            ids = ((y, x), (y, x + 1), (y + 1, x + 1), (y + 1, x))
            for corners in (ids[:3], (ids[0], ids[2], ids[3])):
                segment = []
                for u, v in zip(corners, corners[1:] + corners[:1]):
                    a, b = points[u], points[v]
                    if (a[2] <= plane) != (b[2] <= plane):
                        f = (plane - a[2]) / (b[2] - a[2])
                        segment.append(a[:2] + f * (b[:2] - a[:2]))
                if len(segment) == 2:
                    (affected if any(missing[c] for c in corners) else known).append(segment)
    return [np.asarray(g).reshape(-1, 2, 2) for g in [known, affected]]


def surface(ct, points, missing):
    """Interpolate the two triangles on the NW-SE diagonal, axis order ZYX."""
    density = 20
    h, w = np.array(points.shape[:2]) - 1
    y, x = (np.indices((h * density, w * density)) + 0.5) / density
    r, c = np.floor(y).astype(int), np.floor(x).astype(int)
    f, g = y - r, x - c
    j, k = r + (f > g), c + (f <= g)
    p0, p1, p2 = points[r, c], points[j, k], points[r + 1, c + 1]
    mapped = (
        (1 - np.maximum(f, g))[..., None] * p0
        + abs(f - g)[..., None] * p1
        + np.minimum(f, g)[..., None] * p2
    )
    if mapped.min() < 0 or np.any(mapped > np.array(ct.shape[::-1]) - 1):
        raise ValueError("Volume does not cover the local surface")
    intensity = map_coordinates(
        ct, mapped[..., ::-1].transpose((2, 0, 1)), order=1, prefilter=False, output=float
    )
    hole = missing[r, c] | missing[j, k] | missing[r + 1, c + 1]
    return numerics(np.rint(intensity)), numerics(hole.astype(np.uint8))


def ruler(known, center):
    """Bisect a visible interruption using the end points of *observed* lines."""
    ends = {}
    for p in known.reshape(-1, 2):
        key = tuple(np.round(p, 5))
        if key in ends:
            del ends[key]
        else:
            ends[key] = p
    if len(ends) < 4:
        return None
    near = sorted(ends.values(), key=lambda p: norm(p - center))
    l, r = near[:2]
    if norm(l - r) < 6 or (l - center) @ (r - center) > 0:
        return None
    u = np.array([r[1] - l[1], l[0] - r[0]]) / norm(r - l)
    if u[np.argmax(abs(u))] < 0:
        u = -u
    return np.stack(((l + r) / 2, u))


def intercept(lines, guide):
    if guide is None:
        return None
    mid, axis = guide
    normal = np.array([axis[1], -axis[0]])
    result = []
    for a, b in lines:
        first, second = (a - mid) @ normal, (b - mid) @ normal
        if (first <= 0) != (second <= 0):
            p = a + (b - a) * first / (first - second)
            result.append(float((p - mid) @ axis))
    if len(result) != 1 or abs(result[0]) > 28:
        return None
    return round(result[0], 3)


def review(name, rc, ct, q, missing, origin, voxel, reference=None, context=""):
    """All q coordinates are relative to the native volume crop."""
    mask = np.pad(missing, 3)
    if not mask.any() or mask.shape != q.shape[:2]:
        raise ValueError("Mismatch between frame and mask")
    if q[~mask].min() < 0 or np.any(q[~mask] > (np.asarray(ct.shape[::-1]) - 1)):
        raise ValueError("The complete measured frame must lie in this volume")
    measured = q.copy()
    measured[mask] = np.nan
    models, issues = estimate(measured, missing)
    methods = {}
    for n in ("arc", "sheet"):
        q2 = measured.copy()
        q2[mask] = models[n][missing]
        methods[n] = q2
    if reference is not None:
        methods["reference"] = reference
    # A local linear model of the observed sites sets the plane and viewport.
    # No reference locations or either reconstruction are used to aim.
    coord = np.indices(q.shape[:2]).reshape(2, -1).T.reshape(*q.shape[:2], 2)
    basis = np.column_stack((coord[~mask], np.ones((int((~mask).sum()), 1))))
    fit = np.linalg.lstsq(basis, q[~mask], rcond=None)[0]
    target = np.r_[coord[mask].mean(0), 1.0]
    center = np.round(np.einsum("a,ab->b", target, fit)).astype(int)
    start = center[:2] - SIDE // 2
    x_offset, y_offset = start
    frames = []
    for z in (center[2] + np.array(SLICES)).tolist():
        if not 0 <= z < len(ct):
            raise ValueError("No CT coverage for selected slice")
        x1, y1 = max(0, x_offset), max(0, y_offset)
        x2, y2 = np.minimum(start + SIDE, ct.shape[:0:-1])
        rect = ct[z, y1:y2, x1:x2]
        view = np.zeros((SIDE, SIDE), np.uint8)
        dx, dy = x1 - x_offset, y1 - y_offset
        view[dy : dy + len(rect), dx : dx + rect.shape[1]] = rect
        lines = {}
        observed = None
        for k, v in methods.items():
            fixed, new = cross_lines(v, mask, z)
            if observed is None:
                observed = fixed
            else:
                np.testing.assert_allclose(fixed, observed, atol=1.0e-7, rtol=0)
            lines[k] = new - start
        known = observed - start
        guide = ruler(known, center[:2] - start)
        hits = {k: intercept(segs, guide) for k, segs in lines.items()}
        if any(x is None for x in hits.values()):
            guide = None
        frames.append(
            {
                "z": int(z + origin[2]),
                "view": numerics(view),
                "bounds": [int(v) for v in (dx, dy, rect.shape[1], rect.shape[0])],
                "lines": {k: v.round(3).tolist() for k, v in {**lines, "known": known}.items()},
                "guide": guide.round(6).tolist() if guide is not None else None,
                "hits": hits,
            }
        )
    strips = {}
    errs = {}
    for k, q2 in methods.items():
        strips[k], blind = surface(ct, q2, mask)
        if reference is not None and k != "reference":
            n = normals(reference)[mask]
            errs[k] = float(np.mean(abs(dot((q2 - reference)[mask], n))))
    discrepancy = norm((methods["sheet"] - methods["arc"])[mask])
    return {
        "name": name,
        "rc": [int(v) for v in rc],
        "um": float(voxel),
        "n": int(missing.sum()),
        "context": context,
        "mask": missing.astype(int).tolist(),
        "strips": strips,
        "maskData": blind,
        "frames": frames,
        "status": "Hold" if issues else "Inspect",
        "flags": issues,
        "mae": errs,
        "delta": round(float(discrepancy.max()), 3),
        "origin": (start + origin[:2]).tolist(),
    }


def examples():
    actual = [
        (
            "focus/20250703025628-178-108.npz",
            "PHerc1447",
            (178, 108),
            8.640,
            "Largest opening to pass in the 54-chart survey. Segment 20250703025628.",
        ),
        (
            "focus/20250702235910-34-92.npz",
            "PHerc1447",
            (34, 92),
            8.640,
            "Largest disagreement to pass in the survey. Segment 20250702235910.",
        ),
        (
            "holes/hole-134-72.npz",
            "PHerc0139",
            (134, 72),
            9.362,
            "The first of two square openings in segment 20250108000000.",
        ),
        (
            "holes/hole-270-245.npz",
            "PHerc0139",
            (270, 245),
            9.362,
            "The other square opening in segment 20250108000000.",
        ),
    ]
    for path, name, rc, um, context in actual:
        with np.load(ROOT / path, allow_pickle=False) as f:
            ct, org = f["ct_zyx"], f["origin_xyz"]
            xyz = f["xyz_global"].astype(float)
        m = (~np.isfinite(xyz).all(-1) | (xyz < 0).any(-1))[3:-3, 3:-3]
        yield review(name, rc, ct, xyz - org, m, org, um, context=context)
    examples = json.loads((ROOT / "data" / "manifest.json").read_text())["samples"]
    for name in (
        "PHerc0139_a",
        "PHerc0139_b",
        "PHerc0841_a",
        "PHerc0841_b",
        "PHerc0009B_a",
        "PHerc0009B_b",
    ):
        entry = examples[name]
        with np.load(ROOT / "data" / (name + ".npz"), allow_pickle=False) as f:
            ct, org, xyz = f["ct_zyx"], f["origin_xyz"], f["xyz"].astype(float)
        start = np.array(entry["start_rc"]) + 3
        context = "5 × 5 central mask on the earlier " + name[-1].upper() + " crop."
        if name == "PHerc0009B_b":
            context += " The original trace appears to cross a void. Its coordinates are an unreliable physical guide."
        if name == "PHerc0841_b":
            context += " Several layers run close together here."
        yield review(
            entry["scroll"],
            start,
            ct,
            xyz,
            np.ones((5, 5), bool),
            org,
            entry["voxel_um"],
            xyz,
            context,
        )


def local_example(chart_path, shape, row, col, crop, credit):
    """Inspect a local gap with a user-supplied, native-level uint8 ZYX crop."""
    chart = read_chart(chart_path, shape)
    candidate = find_shape(chart, row, col)
    with np.load(crop, allow_pickle=False) as f:
        ct = f["ct_zyx"]
        org = f["origin_xyz"]
        um = float(f["voxel_um"])
        if (
            ct.ndim != 3
            or ct.dtype != np.uint8
            or org.shape != (3,)
            or org.dtype.kind not in "iu"
            or np.any(org < 0)
            or np.any(org.astype(float) + ct.shape[::-1] > np.asarray(chart.shape_zyx[::-1]))
            or not np.isfinite(um)
            or um <= 0
        ):
            raise ValueError("Check CT type, extent, origin and native pitch")
    m = np.array(candidate.report["footprint"], bool)
    view = review("Local chart", (row, col), ct, candidate.patch - org, m, org, um, context=credit)
    if candidate.report["reasons"]:
        view["status"] = "Hold"
        view["flags"] = candidate.report["reasons"]
    return view


def write_page(target, records, credit, example):
    template = (HERE / "reader.html").read_text(encoding="utf-8")
    data = json.dumps(
        {"cases": records, "credit": credit, "example": example},
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    if template.count("__VOLUME_DATA__") != 1:
        raise ValueError("Invalid template")
    with target.open("x", encoding="utf-8") as f:
        f.write(template.replace("__VOLUME_DATA__", data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--examples", action="store_true")
    group.add_argument("--chart", type=Path)
    parser.add_argument("--shape-zyx", nargs=3, type=int)
    parser.add_argument("--at", nargs=2, type=int, metavar=("ROW", "COL"))
    parser.add_argument(
        "--crop", type=Path, help="Native NPZ containing ct_zyx, origin_xyz, voxel_um"
    )
    parser.add_argument("--credit", help="Data source and license for this view")
    a = parser.parse_args()
    if a.examples:
        write_page(a.out, list(examples()), CREDIT, True)
    else:
        if not (a.at and a.crop and a.credit):
            parser.error("Supply --at, --crop and --credit for a local review")
        record = local_example(a.chart, a.shape_zyx, *a.at, a.crop, a.credit)
        write_page(a.out, [record], a.credit, False)


if __name__ == "__main__":
    main()
