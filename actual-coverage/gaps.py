"""Count existing chart gaps. No reconstruction, optimization or reference score."""

import argparse
import csv
import io
from collections import Counter

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import find_objects, label

from catalog import AXES, ROOT
from geometry import local_path, verify

BORDER = 3
MAX_SIZE = 9
CATEGORIES = ("exact_1", "exact_2", "exact_3", "exact_4", "exact_5", "stripe", "rectangle", "irregular")
METRICS = (
    "nodes",
    "missing_xyz",
    "invalid_other",
    "enclosed",
    "small_enclosed",
    "raw_3",
    "raw_5",
    "isolated",
    *CATEGORIES,
    "fits_3",
    "fits_5",
    "irregular_3",
    "irregular_5",
)


def node_masks(row):
    valid = missing = None
    for axis, extent in zip(AXES, reversed(row["shape_zyx"])):
        with tifffile.TiffFile(local_path(row, axis)) as t:
            page = t.pages[0]
            if (
                len(t.pages) != 1
                or page.dtype != np.float32
                or len(page.shape) != 2
                or page.size > 1_000_000
            ):
                raise ValueError("Unexpected coordinate TIFF")
            if page.compression == tifffile.COMPRESSION.LZW:
                # Pillow's bundled libtiff handles predictor 3 without imagecodecs.
                with Image.open(local_path(row, axis)) as tif:
                    component = np.asarray(tif)
                if component.dtype != np.float32 or component.shape != page.shape:
                    raise ValueError("LZW decoder changed geometry or dtype")
            else:
                component = page.asarray()
        if valid is None:
            valid = np.ones(component.shape, bool)
            missing = valid.copy()
        if valid.shape != component.shape:
            raise ValueError("Coordinate dimensions disagree")
        valid &= np.isfinite(component) & (component >= 0) & (component < extent)
        missing &= component == -1
    return valid, missing


def category(h, w, n):
    if n != h * w:
        return "irregular"
    if h == w and h <= 5:
        return "exact_" + str(h)
    if min(h, w) <= 2 and h != w:
        return "stripe"
    return "rectangle"


def count(valid, missing):
    """Tabulate connected -1 regions and keep one location per framed component."""
    if valid.ndim != 2 or valid.shape != missing.shape or (valid & missing).any():
        raise ValueError("Invalid masks")
    height, width = valid.shape
    bad = ~valid
    counts = Counter(
        nodes=valid.size, missing_xyz=int(missing.sum()), invalid_other=int((bad & ~missing).sum())
    )
    groups, total = label(missing, structure=np.ones((3, 3), bool))
    sizes = np.bincount(groups.ravel(), minlength=total + 1)
    records = []
    for idx, (rs, cs) in enumerate(find_objects(groups), 1):
        r, c = rs.start, cs.start
        if r == 0 or c == 0 or rs.stop == height or cs.stop == width:
            continue
        counts["enclosed"] += 1
        h, w = rs.stop - r, cs.stop - c
        if max(h, w) > MAX_SIZE:
            continue
        counts["small_enclosed"] += 1
        n = int(sizes[idx])
        kind = category(h, w, n)
        if kind in ("exact_3", "exact_5"):
            counts["raw_" + str(h)] += 1

        def isolated(top, left, rows, cols, cells=n):
            # The candidate contains this entire component. Equality rules out
            # all other invalid nodes both inside and throughout its frame.
            a, b = top - BORDER, left - BORDER
            i, j = top + rows + BORDER, left + cols + BORDER
            return a >= 0 and b >= 0 and i <= height and j <= width and int(bad[a:i, b:j].sum()) == cells

        if not isolated(r, c, h, w):
            continue
        counts["isolated"] += 1
        counts[kind] += 1
        record = {"top": r, "left": c, "height": h, "width": w, "missing": n, "kind": kind}
        for size in (3, 5):
            # Choose the most centered valid embedding, breaking ties by row and column.
            # Counting every sliding window instead would count one gap many times.
            choices = [
                ((2 * dr + h - size) ** 2 + (2 * dc + w - size) ** 2, r - dr, c - dc)
                for dr in range(size - h + 1)
                for dc in range(size - w + 1)
                if isolated(r - dr, c - dc, size, size)
            ]
            row, col = "", ""
            if choices:
                _, row, col = min(choices)
                counts["fits_" + str(size)] += 1
                if kind == "irregular":
                    counts["irregular_" + str(size)] += 1
            record[f"top_{size}"] = row
            record[f"left_{size}"] = col
        records.append(record)
    if counts["isolated"] != sum(counts[k] for k in CATEGORIES):
        raise ValueError("Coverage accounting mismatch")
    return counts, records


def csv_file(name, rows, save):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = buf.getvalue().encode()
    path = ROOT / name
    if save and not path.exists():
        with path.open("xb") as out:
            out.write(content)
    if path.read_bytes() != content:
        raise ValueError("Mismatch in " + name)


def summarize(key, counts):
    return dict(**key, **{k: counts[k] for k in METRICS})


def main(save):
    charts, locations, totals = [], [], {}
    grand = Counter()
    for row in verify():
        valid, missing = node_masks(row)
        meta = {"scroll": row["scroll"], "segment": row["mesh"].split("/")[2]}
        stats, records = count(valid, missing)
        charts.append(summarize(dict(**meta, rows=valid.shape[0], columns=valid.shape[1]), stats))
        locations.extend(dict(**meta, **record) for record in records)
        totals.setdefault(row["scroll"], Counter()).update(stats)
        grand.update(stats)
    totals["all"] = grand
    summary = [summarize({"scroll": k}, v) for k, v in totals.items()]
    for row in summary:
        print(row)
    csv_file("charts.csv", charts, save)
    csv_file("gaps.csv", locations, save)
    csv_file("summary.csv", summary, save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write missing tables, never overwrite")
    main(parser.parse_args().save)
