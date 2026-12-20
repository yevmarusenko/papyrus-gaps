"""Fetch only two CT blocks around internal holes of PHerc0139. No implicit downloads."""

import argparse
import json
import urllib.request
import hashlib
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/"
S = 128
RECORDS = [(134, 72), (270, 245)]


def plan(directory):
    mesh = np.stack([tifffile.imread(directory / (a + ".tif")) for a in "xyz"], axis=-1)
    meta = json.loads((directory / "zarray.json").read_text())
    if (
        meta["dtype"] != "|u1"
        or meta["order"] != "C"
        or meta["compressor"] is not None
        or meta["chunks"] != [S] * 3
    ):
        raise ValueError("Unexpected data format")
    for r, c in RECORDS:
        tile = mesh[r - 3 : r + 6, c - 3 : c + 6].copy()
        valid = (tile >= 0).all(-1)
        if valid.sum() != 72 or not (tile[3:6, 3:6] == -1).all():
            raise ValueError("The published mesh no longer has the expected 3 × 3 hole")
        pts = tile[valid]
        lo = np.floor((pts.min(axis=0) - 12) / S).astype(int)
        hi = np.floor((pts.max(axis=0) + 12) / S).astype(int)
        shape = hi + 1 - lo
        if np.prod(shape) > 18 or lo.min() < 0:
            raise ValueError("Area changed")
        yield r, c, tile, valid, lo, shape


def get_tile(r, c, tile, valid, lo, shape, fetch):
    dest = HERE / f"hole-{r}-{c}.npz"
    ct = np.empty(tuple((shape * S)[::-1]), np.uint8)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as x:
            np.testing.assert_array_equal(x["origin_xyz"], lo * S)
            np.testing.assert_array_equal(x["xyz_global"], tile)
            ct[:] = x["ct_zyx"]
    elif not fetch:
        raise FileNotFoundError(dest)
    records = []
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for index in np.ndindex(*shape[::-1]):
        url = ROOT + "/".join(str(int(x)) for x in (lo[::-1] + index))
        bb = tuple(slice(i * S, (i + 1) * S) for i in index)
        if not dest.exists():
            with opener.open(url, timeout=90) as res:
                if res.status != 200 or res.url != url:
                    raise ValueError("Unexpected object response")
                block = res.read(S**3 + 1)
                if len(block) != S**3:
                    raise ValueError("Expected raw volume data")
            ct[bb] = np.frombuffer(block, np.uint8).reshape((S,) * 3)
        records.append(
            {"url": url, "sha256": hashlib.sha256(ct[bb].tobytes()).hexdigest()}
        )
    if not dest.exists():
        with dest.open("xb") as f:
            np.savez_compressed(
                f,
                ct_zyx=ct,
                origin_xyz=S * lo,
                xyz_global=tile,
                valid=valid,
                spacing_vx=20.0,
            )
    print(dest.name, len(records), ct.shape, flush=True)
    return records


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--fetch", action="store_true")
    arg.add_argument(
        "--mesh", type=Path, default=HERE.parent / "data" / "meshes" / "PHerc0139"
    )
    a = arg.parse_args()
    tasks = list(plan(a.mesh))
    if sum(np.prod(rec[-1]) for rec in tasks) > 30:
        raise ValueError("Limit of 30 chunks")
    result = {str(t[:2]): get_tile(*t, a.fetch) for t in tasks}
    log = HERE / "sources.json"
    if log.exists():
        if result != json.loads(log.read_text()):
            raise ValueError("Source changed")
    elif a.fetch:
        with log.open("x") as fp:
            json.dump(result, fp, indent=2)
    else:
        raise FileNotFoundError(log)
