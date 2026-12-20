"""Reproduce an independent four-scroll TIFXYZ set, with no scan data or rendering.

By default, read and verify the local files. --fetch enables missing files only.
The manifest is pinned on first retrieval and never overwritten by this script.
"""

import argparse
import hashlib
import http.client
import json
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parent
HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
MANIFEST = ROOT / "manifest.json"
CAP = 5_000_000
# Fixed public keys. Last values are length of each axis, length of meta.json and voxel pitch in µm.
SOURCES = {
    "PHerc0211": (
        (
            "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/"
            "20261028201525-on-20250821151803-9.362um.tifxyz/"
        ),
        "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/",
        103334, 285, 9.362,
    ),
    "PHerc0306B": (
        (
            "PHerc0306B/segments/20261028110559-w074own_touchup_V5Rc/mesh/"
            "20261028110559-on-20250521133212-8.64um.tifxyz/"
        ),
        "PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/",
        334278, 282, 8.64,
    ),
    "PHerc0343": (
        (
            "PHerc0343/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/mesh/"
            "20261007213123-on-20250521140437-8.64um.tifxyz/"
        ),
        "PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/",
        180482, 290, 8.64,
    ),
    "PHerc0814": (
        (
            "PHerc0814/segments/20250925161630-auto_grown_20250925161630635/mesh/"
            "20250925161630-on-20250804134230-9.362um.tifxyz/"
        ),
        "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/",
        980534, 292, 9.362,
    ),
}


def keys():
    for name, (mesh, volume, axis_size, meta_size, _) in SOURCES.items():
        for axis in "xyz":
            filename = axis + ".tif"
            yield name, filename, mesh + filename, axis_size
        yield name, "meta.json", mesh + "meta.json", meta_size
        # Geometry metadata only. No volume chunks are requested.
        yield name, "zarray.json", volume + "0/.zarray", 8_192
        yield name, "zattrs.json", volume + ".zattrs", 32_768


def get(key, limit):
    # Direct HTTPS without credentials, redirects or retries. Check length before reading.
    conn = http.client.HTTPSConnection(HOST, timeout=24)
    try:
        conn.request("GET", "/" + key)
        response = conn.getresponse()
        size = int(response.getheader("Content-Length", "-1"))
        if response.status != 200 or not 0 < size <= limit or response.getheader("Transfer-Encoding"):
            raise ValueError(f"Unexpected public object response for {key} ({response.status}, {size})")
        body = response.read(size)
        if len(body) != size:
            raise ValueError(f"Truncated object {key}")
        return body
    finally:
        conn.close()


def files(fetch, pinned):
    records = {name: {} for name in SOURCES}
    if sum(limit for *_, limit in keys()) > CAP:
        raise ValueError("Transfer plan exceeds budget")
    read_bytes = 0
    for name, filename, key, limit in keys():
        path = ROOT / "meshes" / name / filename
        if path.resolve() != path:
            raise ValueError(f"Unexpected linked path {path}")
        exists = path.exists()
        if exists:
            if path.stat().st_size > limit:
                raise ValueError(f"Oversize local file {path}")
            raw = path.read_bytes()
        elif fetch:
            raw = get(key, limit)
            read_bytes += len(raw)
        else:
            raise FileNotFoundError(path)
        if filename not in {"zarray.json", "zattrs.json"} and len(raw) != limit:
            raise ValueError(f"Unexpected object size for {key}")
        record = {
            "url": f"https://{HOST}/{key}",
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        if pinned is not None and record != pinned["files"][name][filename]:
            raise ValueError(f"Source mismatch for {key}")
        records[name][filename] = record
        if not exists:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                output.write(raw)
    print("Downloaded payload bytes", read_bytes)
    return records


def complete_windows(valid):
    """All 9x9 windows where every node exists, addressed by zero-based top left."""
    if valid.ndim != 2 or min(valid.shape) < 9:
        raise ValueError("A 2-D mask at least 9 by 9 is required")
    # Summed-area table counts missing nodes without storing a tiled copy of the grid.
    acc = np.pad((~valid).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return acc[9:, 9:] - acc[:-9, 9:] - acc[9:, :-9] + acc[:-9, :-9] == 0


def inspect(name):
    path = ROOT / "meshes" / name
    meta, array, attrs = (json.loads((path / f).read_text()) for f in ("meta.json", "zarray.json", "zattrs.json"))
    if meta["format"] != "tifxyz" or not np.allclose(meta["scale"], [0.05, 0.05]):
        raise ValueError("Unexpected TIFXYZ geometry")
    ms = attrs["multiscales"][0]
    level = ms["datasets"][0]
    if ([a["name"] for a in ms["axes"]] != list("zyx") or level["path"] != "0"
            or level["coordinateTransformations"][0]["scale"] != [1, 1, 1]):
        raise ValueError("Unexpected native volume axes or scale")
    shape = array["shape"]
    valid = None
    for axis, extent in zip("xyz", reversed(shape)):
        with tifffile.TiffFile(path / (axis + ".tif")) as tif:
            page = tif.pages[0]
            if len(tif.pages) != 1 or len(page.shape) != 2 or page.dtype != np.float32 or page.size > 1_000_000:
                raise ValueError(f"Unexpected TIFF for {name}/{axis}")
            values = page.asarray()
        if valid is None:
            valid = np.ones(values.shape, dtype=bool)
        if values.shape != valid.shape:
            raise ValueError("Inconsistent component dimensions")
        valid &= np.isfinite(values) & (values >= 0) & (values < extent)
    windows = complete_windows(valid)
    return {
        "grid_rc": list(valid.shape),
        "native_shape_zyx": shape,
        "voxel_um": SOURCES[name][-1],
        "tifxyz_scale": meta["scale"],
        "valid_nodes": int(valid.sum()),
        "complete_9x9": {f"stride_{n}": int(windows[::n, ::n].sum()) for n in (1, 8, 9)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="retrieve missing coordinate TIFFs and sidecars")
    args = parser.parse_args()
    pinned = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else None
    if pinned is None and not args.fetch:
        raise FileNotFoundError(MANIFEST)
    records = files(args.fetch, pinned)
    counts = {name: inspect(name) for name in SOURCES}
    manifest = {"files": records, "counts": counts}
    if pinned is not None and pinned != manifest:
        raise ValueError("Source inventory or completeness counts changed")
    if pinned is None:
        with MANIFEST.open("x") as out:
            json.dump(manifest, out, sort_keys=True, indent=2)
            out.write("\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
