import argparse
import csv
from pathlib import Path

import numpy as np


def assess(rows):
    """Within each band compare methods at exactly the same sites."""
    data = {}
    for row in rows:
        key = tuple(row[k] for k in ("axis", "width", "start", "row", "col"))
        rec = data.setdefault(key, {})
        if row["method"] in rec:
            raise ValueError("Duplicate method")
        rec[row["method"]] = row
    groups = {}
    for key in data:
        groups.setdefault(key[:3], []).append(key)
    table = []
    if not data or any("reversed_ct" not in group for group in data.values()):
        raise ValueError("Input must include the --negative scan control from evaluate.py")
    columns = [
        "linear",
        "regularized",
        "natural",
        "hermite",
        "arc",
        "polyharmonic",
        "spacing",
        "ct",
        "reversed_ct",
    ]
    for label in ["all", "geometry80", "scan80", "both80", "safe", "support", "screen", "review"]:
        values = {m: [] for m in columns}
        cover = 0
        rejected = []
        risk = {m: [[], []] for m in columns}
        accepted = []
        for keys in groups.values():

            def feature(key, name):
                return float(data[key]["spacing"][name])

            if label in ["geometry80", "scan80", "both80"]:
                criterion = {"geometry80": "geometry_risk", "scan80": "scan", "both80": "risk"}[label]
                keep = sorted(keys, key=lambda k: feature(k, criterion))[: round(len(keys) * 0.8)]
            elif label == "review":
                keep = [k for k in keys if feature(k, "screen") and feature(k, "support") >= 0.50]
            elif label == "screen":
                keep = [k for k in keys if feature(k, "screen")]
            elif label == "safe":
                keep = [k for k in keys if feature(k, "safe")]
            elif label == "support":
                keep = [k for k in keys if feature(k, "safe") and feature(k, "support") >= 0.50]
            else:
                keep = keys
            retained = set(keep)
            cover += len(keep)
            for k in keys:
                for m in columns:
                    risk[m][int(k in retained)].append(float(data[k][m]["normal"]))
                (accepted if k in retained else rejected).append(feature(k, "normal"))
            if keep:
                for m in columns:
                    values[m].append(np.mean([float(data[k][m]["normal"]) for k in keep]))
        table.append(
            dict(
                selection=label,
                retained=cover,
                total=len(data),
                bands=len(values["spacing"]),
                **{k: np.mean(v) if v else np.nan for k, v in values.items()},
                **{
                    m + "_" + label: np.mean(v[i]) if v[i] else np.nan
                    for m, v in risk.items()
                    for i, label in enumerate(("out", "in"))
                },
                site_mean=np.mean(accepted) if accepted else np.nan,
                rejected_mean=np.mean(rejected) if rejected else np.nan,
                worst=max(accepted) if accepted else np.nan,
            )
        )
    return table


def table(rows):
    for name in sorted({r["crop"] for r in rows}):
        info = assess([r for r in rows if r["crop"] == name])
        print(name, " retained bands   natural    arc   sheet    CT   worst   out-mean")
        for r in info:
            print(
                f"{r['selection']:12} {r['retained']:5}   {r['bands']:3}   {r['natural']:7.3f} {r['arc']:7.3f} "
                f"{r['spacing']:7.3f} {r['ct']:7.3f} {r['worst']:7.3f}  {r['rejected_mean']:7.3f}"
            )
            yield dict(crop=name, **r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    with a.csv.open() as f:
        rows = list(csv.DictReader(f))
    results = list(table(rows))
    for name in sorted({r["crop"].rsplit("_", 1)[0] for r in results}):
        scores = [
            r for r in results if r["crop"].rsplit("_", 1)[0] == name and r["selection"] == "all"
        ]
        print(
            name,
            "equal crop weights",
            {
                k: round(float(np.mean([r[k] for r in scores])), 4)
                for k in ("linear", "natural", "arc", "polyharmonic", "spacing", "ct", "reversed_ct")
            },
        )
    if a.out:
        with a.out.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
