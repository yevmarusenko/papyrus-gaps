"""Test the shapes of real openings on disjoint, fully measured tiles."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from crossing import dot, norm, normals
from footprints import estimate, footprint

ROOT = Path(__file__).resolve().parent.parent / "actual-coverage"


def data():
    # The public geometry scripts import their neighbors by file name.
    sys.path.insert(0, str(ROOT))
    try:
        from geometry import selection

        return selection()
    finally:
        sys.path.pop(0)


def key(rec):
    return rec["scroll"], rec["mesh"].split("/")[2]


def read(rec):
    components = []
    for k in "xyz":
        path = ROOT.joinpath("xyz", *key(rec), k + ".tif")
        with tifffile.TiffFile(path) as f:
            if f.pages[0].compression == tifffile.COMPRESSION.LZW:
                with Image.open(path) as fp:
                    part = np.asarray(fp).copy()
            else:
                part = f.pages[0].asarray()
        if part.dtype != np.float32 or part.ndim != 2:
            raise ValueError("Unexpected coordinate plane")
        components.append(part)
    grid = np.stack(components, axis=2).astype(float)
    valid = (
        np.isfinite(grid).all(-1) & (grid >= 0).all(-1) & (grid < rec["shape_zyx"][::-1]).all(-1)
    )
    missing = (grid == -1).all(-1)
    return grid, valid, missing


def shapes(items):
    with (ROOT / "gaps.csv").open(newline="") as f:
        cases = list(csv.DictReader(f))
    templates = []
    for rec in items:
        examples = [
            e
            for e in cases
            if (e["scroll"], e["segment"]) == key(rec)
            and max(int(e["height"]), int(e["width"])) <= 5
        ]
        if not examples:
            continue
        _, valid, missing = read(rec)
        for e in examples:
            y, x, h, w = [int(e[k]) for k in ("top", "left", "height", "width")]
            m = missing[y : y + h, x : x + w].copy()
            if (
                m.sum() != int(e["missing"])
                or (~valid[y - 3 : y + h + 3, x - 3 : x + w + 3]).sum() != m.sum()
            ):
                raise ValueError("Gap inventory changed")
            try:
                footprint(m)
            except ValueError:
                continue
            templates.append(m)
    if len(templates) != 98 or math.gcd(37, len(templates)) != 1:
        raise ValueError("Mask inventory changed")
    return templates


def evaluate(frame, m, step):
    hidden = frame.copy()
    hidden[3:-3, 3:-3][m] = np.nan
    methods, reasons = estimate(hidden, m, step)
    true = frame[3:-3, 3:-3][m]
    n = normals(frame)[3:-3, 3:-3][m]
    if np.min(norm(n)) < 0.99:
        raise ValueError("Degenerate reference")
    results = {}
    for name in ("arc", "smooth", "sheet"):
        proposal = methods[name]
        filled = hidden.copy()
        filled[3:-3, 3:-3] = proposal
        residual = proposal[m] - true
        err = np.abs(dot(residual, n))
        flipped = dot(normals(filled)[3:-3, 3:-3][m], n) <= 0
        results[name] = err, norm(residual), flipped
    return not reasons, results


def run(out):
    items = data()
    templates = shapes(items)
    out.mkdir(exist_ok=False)
    with (out / "shapes.json").open("x") as f:
        json.dump([m.astype(int).tolist() for m in templates], f)
    totals = defaultdict(list)
    excluded = defaultdict(int)
    with (out / "gaps.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "specimen",
                "segment",
                "y",
                "x",
                "pattern",
                "n",
                "screen",
                "method",
                "mae",
                "max",
                "n4",
                "euclidean",
                "flips",
            )
        )
        for idx, rec in enumerate(items):
            source, segment = key(rec)
            q, valid, missing = read(rec)
            if not np.all(valid | missing):
                excluded["invalid_charts"] += 1
                continue
            excluded["valid_charts"] += 1
            t = 0
            for y in range(0, len(q) - 10, 11):
                for x in range(0, q.shape[1] - 10, 11):
                    if not valid[y : y + 11, x : x + 11].all():
                        excluded["incomplete"] += 1
                        continue
                    pat = (37 * t + 13 * idx) % len(templates)
                    t += 1
                    m = templates[pat]
                    h, a = m.shape
                    row = y + (11 - h) // 2
                    col = x + (11 - a) // 2
                    patch = q[row - 3 : row + h + 3, col - 3 : col + a + 3]
                    try:
                        accepted, results = evaluate(patch, m, 1.0 / np.mean(rec["scale"]))
                    except ValueError as error:
                        if str(error) not in ("Degenerate reference", "Coincident frame sites"):
                            raise
                        excluded[str(error)] += 1
                        continue
                    for name, (err, dist, flip) in results.items():
                        w.writerow(
                            (
                                source,
                                segment,
                                row,
                                col,
                                pat,
                                len(err),
                                int(accepted),
                                name,
                                err.mean(),
                                err.max(),
                                int((err >= 4).sum()),
                                dist.mean(),
                                int(flip.sum()),
                            )
                        )
                        for group in ("all", "screen" if accepted else "flagged"):
                            totals[source, group, name].append((err, dist, flip))
            print(idx, source, t, flush=True)
    with (out / "summary.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "specimen",
                "group",
                "method",
                "cases",
                "sites",
                "mae",
                "p95",
                "max",
                "n4",
                "euclid",
                "flips",
                "better",
                "worse",
            )
        )
        for (source, group, method), records in sorted(totals.items()):
            err, dist, flips = map(np.concatenate, zip(*records))
            comp = totals[source, group, "arc"]
            diff = np.array([a[0].mean() - b[0].mean() for a, b in zip(records, comp)])
            w.writerow(
                (
                    source,
                    group,
                    method,
                    len(records),
                    len(err),
                    err.mean(),
                    np.percentile(err, 95),
                    err.max(),
                    int((err >= 4).sum()),
                    dist.mean(),
                    int(flips.sum()),
                    int((diff < 0).sum()),
                    int((diff > 0).sum()),
                )
            )
    with (out / "counts.json").open("x") as f:
        json.dump(dict(excluded), f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
