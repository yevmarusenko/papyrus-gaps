"""Read selected geometry from disk. Explicit --fetch retrieves only missing objects."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from catalog import AXES, ROOT, cost, eligible, read, sha

LIMIT = 58_000_000
INVENTORY = ROOT / "inventory.json"
MANIFEST = ROOT / "sources.json"


def selection():
    inventory = json.loads(INVENTORY.read_text())
    choices = []
    for name in sorted({r["scroll"] for r in inventory["rows"]}):
        group = [r for r in inventory["rows"] if r["scroll"] == name and eligible(r)]
        group.sort(key=lambda r: r["mesh"])
        if sum(map(cost, group)) > 10_000_000:
            group = group[::2]
        for row in group:
            source = row["volume"]
            shape = inventory["volumes"][source]["shape_zyx"]
            choices.append(dict(**row, shape_zyx=shape))
    if sum(map(cost, choices)) >= LIMIT or len(choices) != 54:
        raise ValueError("Selection changed")
    return choices


def local_path(row, axis):
    segment = row["mesh"].split("/")[2]
    path = ROOT / "xyz" / row["scroll"] / segment / axis
    if axis not in AXES or path.resolve() != path or not path.is_relative_to(ROOT / "xyz"):
        raise ValueError("Unexpected coordinate path")
    return path


def process(row, fetch, pinned):
    hashes = {}
    payload = 0
    for axis in AXES:
        path = local_path(row, axis)
        key = row["mesh"] + axis
        size = row["sizes"][axis]
        existing = path.exists()
        if existing:
            if path.stat().st_size != size:
                raise ValueError(f"Wrong file size for {path}")
            raw = path.read_bytes()
        elif fetch:
            raw = read(key, size)
            payload += len(raw)
        else:
            raise FileNotFoundError(path)
        digest = sha(raw)
        if len(raw) != size or pinned is not None and digest != pinned[key]:
            raise ValueError(f"Source changed for {key}")
        hashes[key] = digest
        if not existing:
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as fp:
                fp.write(raw)
    return hashes, payload


def verify(fetch=False):
    previous = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else None
    if previous is None and not fetch:
        raise FileNotFoundError(MANIFEST)
    rows = selection()
    records = {}
    payload = 0
    with ThreadPoolExecutor(max_workers=3) as workers:
        jobs = [workers.submit(process, row, fetch, previous) for row in rows]
        for job in jobs:
            hashes, count = job.result()
            records.update(hashes)
            payload += count
    if previous is not None and records != previous or len(records) != 3 * len(rows):
        raise ValueError("Inconsistent source manifest")
    if previous is None:
        with MANIFEST.open("x") as out:
            json.dump(records, out, indent=2, sort_keys=True)
            out.write("\n")
    print("Charts", len(rows), "coordinate bytes", sum(map(cost, rows)), "new bytes", payload)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    verify(parser.parse_args().fetch)
