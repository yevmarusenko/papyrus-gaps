"""Secondary mesh-only check. Use every eligible non-overlapping tile on the fixed lattice."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile

from crossing import consistent, controls, dot, fill, norm, normals, screening


def load(path):
    info = json.loads((path / "meta.json").read_text())
    if info["format"] != "tifxyz" or not np.allclose(info["scale"], [0.05, 0.05], rtol=1e-5):
        raise ValueError("Expected the original near-20-voxel spacing")
    return np.stack([tifffile.imread(path / (a + ".tif")) for a in "xyz"], axis=-1).astype(float)


def lattice(mesh, excluded, side):
    for i in range(0, len(mesh) - side + 1, side):
        for j in range(0, mesh.shape[1] - side + 1, side):
            tile = mesh[i : i + side, j : j + side]
            if any(i < r + 11 and r < i + side and j < c + 11 and c < j + side for r, c in excluded):
                yield i, j, "overlap", None
            elif not np.isfinite(tile).all() or tile.min() < 0:
                yield i, j, "missing", None
            else:
                yield i, j, "ok", tile


def measure(q, width):
    left, right = q[:, :3].copy(), q[:, -3:].copy()
    good = consistent(left, right, width, 20.0)
    base = controls(left, right, width)
    methods = {name: base[name] for name in ("linear", "hermite", "natural", "arc")}
    methods["polyharmonic"] = fill(left, right, width, refine=False)
    methods["spacing"] = fill(left, right, width)
    screen = screening(left, right, methods["spacing"], methods["arc"], 20.0)
    target = q[:, 3:-3]
    nri = normals(q)[:, 3:-3]
    if np.min(norm(nri)) < 0.99:
        raise ValueError("Degenerate reference")
    for name, p in methods.items():
        assert p.shape == target.shape and np.isfinite(p).all()
        nerr = np.abs(dot(p - target, nri))
        dist = norm(p - target)
        flip = dot(normals(np.concatenate((left, p, right), axis=1))[:, 3:-3], nri) <= 0
        for subset, mask in [
            ("all", np.ones(len(q), dtype=bool)),
            ("consistent", good),
            ("screen", screen),
        ]:
            if np.any(mask):
                yield name, subset, nerr[mask], dist[mask], flip[mask], mask


def evaluate(grid, exclude, scroll, width, writer):
    groups = {}
    count = {"overlap": 0, "missing": 0, "valid_tiles": 0, "degenerate_axes": 0}
    for r, c, status, tile in lattice(grid, exclude, width + 6):
        if status != "ok":
            count[status] += 1
            continue
        count["valid_tiles"] += 1
        for ax, q in ((1, tile), (0, tile.transpose(1, 0, 2))):
            try:
                stats = list(measure(q, width))
            except ValueError as e:
                if str(e) not in ("Degenerate reference", "Coincident anchors in a bank"):
                    raise
                count["degenerate_axes"] += 1
                continue
            for method, subset, err, dist, flip, mask in stats:
                i, j = np.unravel_index(np.argmax(err), err.shape)
                # A subset can omit some rows, so locate the original row ordinal.
                i = np.flatnonzero(mask)[i]
                writer.writerow(
                    [
                        scroll,
                        width,
                        r,
                        c,
                        ax,
                        method,
                        subset,
                        err.size,
                        err.mean(),
                        dist.mean(),
                        err.max(),
                        int(i),
                        int(j),
                        np.sum(err >= 4),
                        np.sum(dist >= 4),
                        flip.sum(),
                    ]
                )
                groups.setdefault((method, subset), []).append(
                    (err.ravel(), dist.ravel(), flip.sum())
                )
    for (method, subset), seq in groups.items():
        y = np.concatenate([a for a, _, _ in seq])
        per = np.array([a.mean() for a, _, _ in seq])
        eu = np.mean([b.mean() for _, b, _ in seq])
        arc = np.array([a.mean() for a, _, _ in groups["arc", subset]])
        yield dict(
            scroll=scroll,
            width=width,
            method=method,
            subset=subset,
            **count,
            bands=len(seq),
            sites=len(y),
            mae=per.mean(),
            euclid=eu,
            p95=np.percentile(y, 95),
            worst=y.max(),
            big=int((y >= 4).sum()),
            euclidean_big=int(sum((d >= 4).sum() for _, d, _ in seq)),
            flips=int(sum(k for _, _, k in seq)),
            better_than_arc=int(np.sum(per < arc)),
            worse_than_arc=int(np.sum(per > arc)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("scroll", nargs="+")
    args = p.parse_args()
    samples = json.loads((args.data / "manifest.json").read_text())["samples"]
    out = args.directory
    out.mkdir(parents=True, exist_ok=False)
    results = []
    with (out / "bands.csv").open("x", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            (
                "scroll",
                "width",
                "r",
                "c",
                "axis",
                "method",
                "subset",
                "sites",
                "mae",
                "euclidean",
                "max",
                "worst_row",
                "worst_col",
                "big",
                "euclidean_big",
                "flips",
            )
        )
        for sc in args.scroll:
            omit = [item["start_rc"] for key, item in samples.items() if key.startswith(sc + "_")]
            if len(omit) != 2:
                raise ValueError("Expected two excluded crops")
            grid = load(args.data / "meshes" / sc)
            for width in (5, 8):
                rows = list(evaluate(grid, omit, sc, width, w))
                if not rows:
                    raise RuntimeError("No complete tiles")
                for row in rows:
                    if row["method"] in ("arc", "natural", "spacing"):
                        print(
                            sc,
                            width,
                            row["subset"],
                            row["method"],
                            row["bands"],
                            row["sites"],
                            *(
                                round(row[k], 3)
                                for k in ("mae", "p95", "worst", "big", "flips", "better_than_arc")
                            ),
                            flush=True,
                        )
                results += rows
    with (out / "summary.csv").open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
