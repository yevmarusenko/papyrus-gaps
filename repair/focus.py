"""Read two small PHerc1447 CT neighborhoods, offline by default.

The first mask has the most missing points. The second has the largest
distance between proposals. Both selections precede viewing the scan.
"""

import argparse
import hashlib
import http.client
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from footprint_benchmark import ROOT, data, key
from propose import find_shape, read_chart

HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
PREFIX = "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/"
TARGET = Path(__file__).resolve().parent.parent / "focus"
CASES = (("20250703025628", 178, 108), ("20250702235910", 34, 92))
EDGE = 128


def plan():
    for prefix, row, col in CASES:
        (rec,) = [r for r in data() if key(r)[1].startswith(prefix)]
        if rec["volume"] + "0/" != PREFIX:
            raise ValueError("Unexpected source volume")
        folder = ROOT.joinpath("xyz", *key(rec))
        chart = read_chart(folder, rec["shape_zyx"])
        choice = find_shape(chart, row, col)
        if choice.report["status"] != "inspect":
            raise ValueError("Expected a reviewable gap")
        q = choice.patch.copy()
        q[3:-3, 3:-3] = choice.proposal
        lo = np.floor((q.min((0, 1)) - 10) / EDGE).astype(int)
        hi = np.floor((q.max((0, 1)) + 10) / EDGE).astype(int)
        ext = (hi + 1 - lo)[::-1]
        if np.prod(ext) != 12 or lo.min() < 0:
            raise ValueError("Unexpected number of chunks")
        yield prefix, row, col, lo, ext, choice.patch


def get_remote(name):
    for attempt in range(4):
        try:
            return read_block(name)
        except (http.client.HTTPException, OSError):
            if attempt == 3:
                raise
    raise RuntimeError("Unavailable block")


def read_block(name):
    conn = http.client.HTTPSConnection(HOST, timeout=32)
    try:
        conn.request("GET", "/" + name)
        response = conn.getresponse()
        buf = response.read(EDGE**3 + 1)
        if response.status != 200 or len(buf) != EDGE**3:
            raise ValueError("Expected a native raw chunk")
        return np.frombuffer(buf, np.uint8).reshape((EDGE,) * 3)
    finally:
        conn.close()


def assemble(case, fetch, pins):
    prefix, r, c, lo, ext, patch = case
    name = TARGET / f"{prefix}-{r}-{c}.npz"
    indices = list(np.ndindex(*ext))
    names = [PREFIX + "/".join(str(v) for v in (lo[::-1] + p)) for p in indices]
    stored = name.is_file()
    if stored:
        with np.load(name, allow_pickle=False) as t:
            ct = t["ct_zyx"]
            np.testing.assert_array_equal(t["origin_xyz"], EDGE * lo)
            np.testing.assert_array_equal(t["xyz_global"], patch)
            if ct.shape != tuple(ext * EDGE) or ct.dtype != np.uint8:
                raise ValueError("Unexpected volume")
    elif not fetch:
        raise FileNotFoundError(name)
    else:
        ct = np.empty(tuple(ext * EDGE), np.uint8)
        with ThreadPoolExecutor(max_workers=3) as pool:
            blocks = list(pool.map(get_remote, names))
    results = {}
    for n, (pos, url) in enumerate(zip(indices, names)):
        region = tuple(slice(i * EDGE, (i + 1) * EDGE) for i in pos)
        if not stored:
            ct[region] = blocks[n]
        results[url] = hashlib.sha256(ct[region].tobytes()).hexdigest()
        if pins and results[url] != pins[url]:
            raise ValueError(f"Chunk changed {url}")
    if not stored:
        with name.open("xb") as f:
            np.savez_compressed(f, ct_zyx=ct, xyz_global=patch, origin_xyz=lo * EDGE, voxel_um=8.64)
    print(name.name, len(results), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    a = parser.parse_args()
    manifest = TARGET / "chunks.json"
    if a.fetch:
        TARGET.mkdir(exist_ok=True)
    pins = json.loads(manifest.read_text()) if manifest.is_file() else {}
    current = {}
    for case in plan():
        current.update(assemble(case, a.fetch, pins))
    if pins and pins != current:
        raise ValueError("Source list changed")
    if not pins and a.fetch:
        with manifest.open("x") as f:
            json.dump(current, f, indent=2, sort_keys=True)
    elif not pins:
        raise FileNotFoundError(manifest)
