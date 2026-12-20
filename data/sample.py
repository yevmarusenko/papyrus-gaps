"""Fetch only selected, anonymous, level-0 TIFXYZ and OME-Zarr records.

A no-argument invocation verifies local data only. Network operations require an
explicit subcommand. See README.md for provenance, attribution and assumptions.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import maximum_filter, minimum_filter

HERE = Path(__file__).resolve().parent
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SCANS = {
    "PHerc0009B": ("20250510172639", "20250521125136-8.640um-1.2m-116keV-masked.zarr"),
    "PHerc0139": ("20250108000000-w025_2025010863", "20250728140407-9.362um-1.2m-113keV-masked.zarr"),
    "PHerc0841": ("20260220213127-w00", "20250821151531-9.366um-1.2m-113keV-masked.zarr"),
}
BLOCK = 128
LIMIT = 69_000_000
MESH_DIR = HERE / "meshes"


def sources(scroll):
    segment, volume = SCANS[scroll]
    scan = volume.split("-1.2m-")[0].replace("8.640um", "8.64um")
    mesh = f"{scroll}/segments/{segment}/mesh/{segment[:14]}-on-{scan}.tifxyz/"
    return mesh, f"{scroll}/volumes/{volume}/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Download:
    """Anonymous GETs to the public S3 HTTPS endpoint, no browser session."""

    def __init__(self):
        self.total = 0

    def read(self, key, cap):
        if cap + self.total > LIMIT:
            raise RuntimeError("transfer cap")
        with urllib.request.urlopen(BASE + key, timeout=25) as r:
            if r.status != 200 or r.url != BASE + key or int(r.headers["Content-Length"]) > cap:
                raise ValueError(f"unexpected response for {key}")
            data = r.read(cap + 1)
            self.total += len(data)
            if len(data) > cap or len(data) != int(r.headers["Content-Length"]):
                raise ValueError(f"bad content length for {key}")
            return data


def load_meshes(download=None):
    source_info = {}
    for scroll in SCANS:
        mesh, volume = sources(scroll)
        files = {name: mesh + name for name in ("x.tif", "y.tif", "z.tif", "meta.json")}
        files.update({"zarray.json": volume + "0/.zarray", "zattrs.json": volume + ".zattrs"})
        directory = MESH_DIR / scroll
        if download:
            directory.mkdir(parents=True, exist_ok=True)
        source_info[scroll] = {}
        for name, key in files.items():
            path = directory / name
            if not path.exists() and download:
                raw = download.read(key, 1_200_000 if name.endswith(".tif") else 32_000)
                with path.open("xb") as output:
                    output.write(raw)
            raw = path.read_bytes()
            source_info[scroll][name] = {"url": BASE + key, "sha256": sha(raw), "bytes": len(raw)}
    return source_info


def mesh_arrays(scroll):
    directory = MESH_DIR / scroll
    xyz = np.stack([tifffile.imread(directory / f"{a}.tif") for a in "xyz"], axis=-1)
    info, array, attrs = (
        json.loads((directory / name).read_text()) for name in ("meta.json", "zarray.json", "zattrs.json")
    )
    assert xyz.ndim == 3 and xyz.dtype == np.float32
    assert info["format"] == "tifxyz" and np.allclose(info["scale"], (0.05, 0.05))
    assert array["zarr_format"] == 2 and array["dtype"] == "|u1"
    assert array["compressor"] is None and array["filters"] is None
    assert array["chunks"] == [BLOCK] * 3 and array["order"] == "C" and array["dimension_separator"] == "/"
    multiscale = attrs["multiscales"][0]
    assert [a["name"] for a in multiscale["axes"]] == list("zyx")
    assert multiscale["datasets"][0]["path"] == "0"
    assert multiscale["datasets"][0]["coordinateTransformations"][0]["scale"] == [1, 1, 1]
    valid = np.isfinite(xyz).all(-1) & (xyz >= 0).all(-1) & (xyz < np.asarray(array["shape"])[::-1]).all(-1)
    return xyz, valid, info


def candidates(scroll, rows, cols, short_axis=1, pad=16):
    xyz, valid, _ = mesh_arrays(scroll)

    def filt(a, f=maximum_filter, h=rows, w=cols):
        return f(a, size=(h, w))[h // 2 : a.shape[0] + 1 - h + h // 2, w // 2 : a.shape[1] + 1 - w + w // 2]

    ok = filt(valid, minimum_filter)
    lo = np.stack([filt(a, minimum_filter) for a in xyz.transpose(2, 0, 1)], axis=-1)
    hi = np.stack([filt(a) for a in xyz.transpose(2, 0, 1)], axis=-1)
    dims = np.array([2, 2, 2])
    dims[short_axis] = 1
    origin = np.floor((lo - pad) / BLOCK).astype(np.int64) * BLOCK
    slack = np.minimum(lo - origin, origin + dims * BLOCK - 1 - hi).min(axis=-1)
    ok &= slack >= pad
    for axis in (0, 1):
        delta = np.diff(xyz, axis=axis)
        err = np.abs(np.linalg.norm(delta, axis=-1) - 20)
        ok &= filt(err, maximum_filter, rows - int(axis == 0), cols - int(axis == 1)) <= 3.5
        bend = np.linalg.norm(np.diff(delta, axis=axis), axis=-1)
        ok &= filt(bend, maximum_filter, rows - 2 * int(axis == 0), cols - 2 * int(axis == 1)) <= 15
    yy, xx = np.nonzero(ok)
    if not len(yy):
        return []
    patches = xyz[
        yy[:, None, None] + np.arange(rows)[None, :, None],
        xx[:, None, None] + np.arange(cols)[None, None, :],
    ]
    central = patches[:, :, cols // 2]
    left = patches[:, :, cols // 2 - 3]
    right = patches[:, :, cols // 2 + 3]
    sag = np.linalg.norm(central - (left + right) * 0.5, axis=-1)
    centre_sag = np.median(sag[:, 2:-2], axis=1)
    items = []
    for i, (r, c) in enumerate(zip(yy, xx)):
        items.append(
            {
                "scroll": scroll,
                "start_rc": [int(r), int(c)],
                "nodes_rc": [rows, cols],
                "margin": round(float(slack[r, c]), 2),
                "origin_xyz": origin[r, c].tolist(),
                "blocks_xyz": dims.tolist(),
                "bend": round(float(centre_sag[i]), 3),
            }
        )
    return items


def plan():
    """Use geometry alone. No CT intensities are observed during selection."""
    chosen = {}
    for scroll in SCANS:
        margin = 12 if scroll == "PHerc0841" else 16
        items = [c for axis in (0, 1, 2) for c in candidates(scroll, 11, 11, axis, margin)]
        # Keep one candidate per block, preferring more context on all sides.
        unique = {}
        for item in sorted(items, key=lambda c: c["margin"]):
            unique[tuple(item["origin_xyz"])] = item
        pool = list(unique.values())
        high = np.percentile([item["bend"] for item in pool], 99)
        b = min(pool, key=lambda item: abs(item["bend"] - high))
        rest = [
            item for item in pool if np.linalg.norm(np.subtract(item["origin_xyz"], b["origin_xyz"])) > 650
        ]
        low = np.percentile([item["bend"] for item in rest], 50)
        a = min(rest, key=lambda item: abs(item["bend"] - low))
        chosen[scroll + "_a"] = a
        chosen[scroll + "_b"] = b
    return chosen


def local_nodes(item):
    xyz, valid, info = mesh_arrays(item["scroll"])
    r, c = item["start_rc"]
    nr, nc = item["nodes_rc"]
    origin = np.array(item["origin_xyz"], dtype=np.int64)
    region = np.s_[r : r + nr, c : c + nc]
    assert valid[region].all()
    nodes = xyz[region] - origin.astype(np.float32)
    margin = np.minimum(nodes, np.array(item["blocks_xyz"]) * BLOCK - 1 - nodes).min()
    assert abs(margin - item["margin"]) < 0.01 and margin >= 12
    size_um = float(SCANS[item["scroll"]][1].split("-")[1].rstrip("um"))
    return {
        "xyz": nodes,
        "valid": valid[region],
        "origin_xyz": origin,
        "voxel_um": np.float64(size_um),
        "spacing_vx": np.float64(1 / info["scale"][0]),
    }


def tiles(item):
    origin = np.asarray(item["origin_xyz"], dtype=int)[::-1]
    assert np.all(origin % BLOCK == 0)
    _, volume = sources(item["scroll"])
    for index in np.ndindex(*item["blocks_xyz"][::-1]):
        key = volume + "0/" + "/".join(map(str, origin // BLOCK + index))
        box = tuple(slice(i * BLOCK, (i + 1) * BLOCK) for i in index)
        yield key, box


def inspect_sample(name, item, download=None):
    local = local_nodes(item)
    path = HERE / f"{name}.npz"
    shape = tuple(q * BLOCK for q in item["blocks_xyz"][::-1])
    if download and not path.exists():
        ct = np.empty(shape, dtype=np.uint8)
        for key, box in tiles(item):
            data = download.read(key, BLOCK**3)
            ct[box] = np.frombuffer(data, dtype=np.uint8).reshape((BLOCK,) * 3)
        with path.open("xb") as output:
            np.savez_compressed(output, ct_zyx=ct, **local)
    with np.load(path, allow_pickle=False) as npz:
        for k, a in local.items():
            np.testing.assert_array_equal(npz[k], a)
        ct = npz["ct_zyx"]
        assert ct.shape == shape and ct.dtype == np.uint8
    blocks = []
    for key, box in tiles(item):
        chunk = ct[box].tobytes()
        blocks.append({"url": BASE + key, "sha256": sha(chunk), "bytes": len(chunk)})
    print(
        name,
        shape,
        "nodes",
        local["xyz"].shape[:2],
        "margin",
        item["margin"],
        "voxel_um",
        local["voxel_um"],
        flush=True,
    )
    return dict(
        **item,
        shape_zyx=shape,
        blocks=blocks,
        xyz_sha256=sha(local["xyz"].astype("<f4").tobytes()),
        voxel_um=local["voxel_um"],
        spacing_vx=local["spacing_vx"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Download only missing public source files and crops"
    )
    parser.add_argument(
        "--plan", action="store_true", help="Print geometry-only plan without retrieving any CT"
    )
    args = parser.parse_args()
    d = Download() if args.fetch else None
    metadata = load_meshes(d)
    selection = plan()
    if args.plan:
        print(json.dumps(selection, indent=2))
        return
    samples = {name: inspect_sample(name, item, d) for name, item in selection.items()}
    keys = [b["url"] for s in samples.values() for b in s["blocks"]]
    assert len(set(keys)) == len(keys) == 24
    manifest = json.dumps({"sources": metadata, "samples": samples}, indent=2, sort_keys=True) + "\n"
    ref = HERE / "manifest.json"
    if ref.exists():
        assert manifest == ref.read_text(), "Source metadata, block hashes or planned coordinates changed"
    elif d:
        with ref.open("x") as f:
            f.write(manifest)
    else:
        raise FileNotFoundError(ref)
    if d:
        print("Downloaded bytes", d.total)
    print("Manifest SHA-256", sha(manifest.encode()))


if __name__ == "__main__":
    main()
