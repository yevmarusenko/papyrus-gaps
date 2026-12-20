"""Withhold full bands from observed real traces and compare on identical sites."""

import argparse
import csv
from pathlib import Path

import numpy as np

from crossing import consistent, normals, screening
from crossing import dot as rowdot
from crossing import propose as repair


def trials(p, comparisons=False):
    with np.load(p, allow_pickle=False) as sample:
        ct = sample["ct_zyx"]
        spacing = float(sample["spacing_vx"])
        xyz = sample["xyz"].astype(float)
        valid = sample["valid"].astype(bool)
        if xyz.shape != valid.shape + (3,) or not valid.all():
            raise ValueError(f"{p.stem} requires a complete observed crop")
    for ax in (1, 0):
        ref = xyz if ax == 1 else xyz.transpose(1, 0, 2)
        reference_normals = normals(ref)
        for width in range(2, 6):
            for start in range(3, ref.shape[1] - width - 2):
                end = start + width
                l, r = ref[:, start - 3 : start].copy(), ref[:, end : end + 3].copy()
                result = repair(ct, l, r, width)
                safe = consistent(l, r, width, spacing)
                screen = screening(l, r, result.controls["spacing"], result.controls["arc"], spacing)
                preds = {**result.controls, "ct": result.surface}
                if comparisons:
                    preds["reversed_ct"] = repair(ct[::-1, ::-1, ::-1], l, r, width).surface
                truth, n = ref[:, start:end], reference_normals[:, start:end]
                assert np.allclose(np.linalg.norm(n, axis=-1), 1)
                for name, pred in preds.items():
                    assert np.isfinite(pred).all() and pred.shape == truth.shape
                    abs_n = np.abs(rowdot(pred - truth, n))
                    dist = np.linalg.norm(pred - truth, axis=-1)
                    new_n = normals(np.concatenate([l, pred, r], axis=1))[:, 3:-3]
                    reversed_normal = rowdot(new_n, n) <= 0
                    for i, j in np.ndindex(truth.shape[:2]):
                        yield {
                            "crop": p.stem,
                            "axis": ax,
                            "width": width,
                            "start": start,
                            "row": i,
                            "col": j,
                            "method": name,
                            "normal": float(abs_n[i, j]),
                            "distance": float(dist[i, j]),
                            "flip": int(reversed_normal[i, j]),
                            "safe": int(safe[i]),
                            "screen": int(screen[i]),
                            "risk": float(result.risk[i, j]),
                            "geometry_risk": float(result.geometry_risk[i, j]),
                            "shift": float(result.offset[i, j]),
                            "support": float(result.supported[i, j]),
                            "motion": float(result.motion[i, j]),
                            "scan": float(result.scan_penalty[i, j]),
                        }


def report(rows):
    for crop in sorted({r["crop"] for r in rows}):
        print(crop, "method    sites  band MAE   Euclidean   p95   n>=4  d>=4    flips")
        for method in dict.fromkeys(row["method"] for row in rows):
            cases = [r for r in rows if r["crop"] == crop and r["method"] == method]
            groups = {}
            if not cases:
                continue
            for r in cases:
                groups.setdefault((r["axis"], r["width"], r["start"]), []).append(r)
            mae = np.mean([np.mean([e["normal"] for e in g]) for g in groups.values()])
            euclid = np.mean([np.mean([e["distance"] for e in g]) for g in groups.values()])
            values = np.array([r["normal"] for r in cases])
            flips = sum(e["flip"] for e in cases)
            print(
                f"{method:15} {len(cases):5}    {mae:6.3f}      {euclid:6.3f}   "
                f"{np.quantile(values, 0.95):6.3f}   {sum(values >= 4):3}   {sum(e['distance'] >= 4 for e in cases):3}    {flips:3}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--negative", action="store_true", help="misregistered CT control")
    args = parser.parse_args()
    rows = [row for path in args.paths for row in trials(path, args.negative)]
    if not rows:
        raise SystemExit("No eligible gaps")
    report(rows)
    if args.csv:
        with args.csv.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
