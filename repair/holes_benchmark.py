"""Non-overlapping whole-mesh test for a square hole within a complete measured frame."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile

from crossing import dot, norm, normals
from enclosure import candidates, screen
from lattice import lattice


def inspect(tile, step):
    visible = tile.copy()
    visible[3:-3, 3:-3] = np.nan
    choices = candidates(visible)
    issues = screen(visible, choices, step)
    target = tile[3:-3, 3:-3]
    ns = normals(tile)[3:-3, 3:-3]
    if np.min(norm(ns)) < 0.99:
        raise ValueError("Degenerate reference")
    for method, p in choices.items():
        if p.shape != target.shape or not np.isfinite(p).all():
            raise RuntimeError("Invalid candidate")
        full = visible.copy()
        full[3:-3, 3:-3] = p
        err = np.abs(dot(p - target, ns))
        euclid = norm(p - target)
        flips = dot(normals(full)[3:-3, 3:-3], ns) <= 0
        yield method, len(issues) == 0, err, euclid, flips


def benchmark(grid, step, source, w, out):
    ledger = {}
    unavailable = 0
    degenerate = 0
    for r, c, status, p in lattice(grid, [], w + 6):
        if status != "ok":
            unavailable += 1
            continue
        try:
            cases = list(inspect(p, step))
        except ValueError as e:
            if str(e) not in (
                "Degenerate reference",
                "Coincident anchors in a bank",
                "Degenerate bank",
            ):
                raise
            degenerate += 1
            continue
        for method, accept, nerr, d, flips in cases:
            out.writerow(
                (
                    source,
                    w,
                    r,
                    c,
                    method,
                    int(accept),
                    nerr.mean(),
                    nerr.max(),
                    (nerr >= 4).sum(),
                    d.mean(),
                    d.max(),
                    (d >= 4).sum(),
                    flips.sum(),
                )
            )
            for category in ["all", "screen"] if accept else ["all", "flagged"]:
                ledger.setdefault((category, method), []).append((nerr, d, flips))
    for (group, method), records in ledger.items():
        E, D, F = (
            np.array([r[0] for r in records]),
            np.array([r[1] for r in records]),
            np.array([r[2] for r in records]),
        )
        reference = np.array([r[0] for r in ledger[group, "arc"]])
        diff = (E - reference).mean(axis=(1, 2))
        yield {
            "source": source,
            "size": w,
            "group": group,
            "method": method,
            "step": step,
            "incomplete": unavailable,
            "degenerate": degenerate,
            "patches": len(E),
            "sites": E.size,
            "mae": E.mean(),
            "median": np.median(E),
            "p95": np.percentile(E, 95),
            "max": E.max(),
            "n4": (E >= 4).sum(),
            "euclid": D.mean(),
            "d4": (D >= 4).sum(),
            "flips": F.sum(),
            "better": int(np.sum(diff < 0)),
            "worse": int(np.sum(diff > 0)),
        }


def run(source, target):
    target.mkdir(parents=True, exist_ok=False)
    with (
        (target / "tiles.csv").open("x", newline="") as tiles,
        (target / "summary.csv").open("x", newline="") as summary,
    ):
        w = csv.writer(tiles)
        w.writerow(
            (
                "source",
                "size",
                "row",
                "column",
                "method",
                "screen",
                "mae",
                "max",
                "n4",
                "euclidean",
                "max_d",
                "d4",
                "flips",
            )
        )
        output = None
        for path in source:
            info = json.loads((path / "meta.json").read_text())
            scale = np.asarray(info["scale"], float)
            if not (
                np.isfinite(scale).all()
                and np.all(scale > 0)
                and np.isclose(scale[0], scale[1], rtol=0.01)
            ):
                raise ValueError("Requires similar positive row and column pitches")
            step = 1.0 / float(np.mean(scale))
            grid = np.stack([tifffile.imread(path / f"{a}.tif") for a in "xyz"], axis=-1).astype(
                float
            )
            if grid.ndim != 3 or grid.shape[-1] != 3:
                raise ValueError("Expected a single 2D XYZ chart")
            for size in (3, 5):
                results = list(benchmark(grid, step, path.name, size, w))
                if not results:
                    raise ValueError(f"No usable complete patches for {path.name}")
                if output is None:
                    output = csv.DictWriter(summary, fieldnames=list(results[0]))
                    output.writeheader()
                output.writerows(results)
                for rec in results:
                    if rec["group"] != "flagged" and rec["method"] in (
                        "arc",
                        "sheet",
                        "smooth",
                        "biharmonic",
                    ):
                        print(
                            path.name,
                            size,
                            rec["group"],
                            rec["method"],
                            rec["patches"],
                            rec["n4"],
                            round(rec["mae"], 4),
                            round(rec["p95"], 4),
                            round(rec["max"], 4),
                            rec["flips"],
                            flush=True,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("mesh", nargs="+", type=Path)
    a = p.parse_args()
    run(a.mesh, a.directory)
