"""Restrict the Vesuvius catalog to newer, standard-resolution TIFXYZ meshes.

Only explicit --inventory contacts the official anonymous S3 endpoint. No images.
"""

import argparse
import gzip
import hashlib
import http.client
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
from urllib.parse import urlencode
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent
HOST = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
S3 = "s3://vesuvius-challenge-open-data"
EXCLUDED = {
    "PHerc0009B": "20250510172639",
    "PHerc0139": "20250108000000-w025_2025010863",
    "PHerc0211": "20261028201525-crop1711-lines123-v9",
    "PHerc0306B": "20261028110559-w074own_touchup_V5Rc",
    "PHerc0343": "20261007213123-concat_w047-w048_R5B2_z9500-11000",
    "PHerc0814": "20250925161630-auto_grown_20250925161630635",
    "PHerc0841": "20260220213127-w00",
}
AXES = ("x.tif", "y.tif", "z.tif")
KEYS = ("meta.json",) + AXES
CONNECTIONS = local()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(key, limit):
    """Bound one anonymous GET, bypassing credentials, redirects and proxy settings."""
    if not hasattr(CONNECTIONS, "client"):
        CONNECTIONS.client = http.client.HTTPSConnection(HOST, timeout=20)
    client = CONNECTIONS.client
    try:
        client.request("GET", "/" + key)
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status} for {key}")
        size = int(response.getheader("Content-Length", "-1"))
        if size > limit or (size < 0 and not key.startswith("?")):
            raise ValueError(f"Length {size} for {key}")
        content = response.read(limit + 1)
        if len(content) > limit or size >= 0 and size != len(content):
            raise ValueError(f"Unexpected response size for {key}")
        if key.endswith(".tif"):
            client.close()
            del CONNECTIONS.client
        return content
    except Exception:
        client.close()
        del CONNECTIONS.client
        raise


def small(key, limit):
    """One retry for small catalog and geometry metadata only."""
    try:
        return read(key, limit)
    except (OSError, http.client.HTTPException):
        return read(key, limit)


def origins(entry, kind=None):
    for data in entry.get("data", []):
        if kind is not None and data["type"] != kind:
            continue
        for origin in data.get("origins", []):
            if any(r["url"] == S3 for r in origin["access_roots"]):
                yield origin["path"]


def candidates(catalog):
    """One conventional 1.2 m masked reconstruction per eligible segment."""
    rows = []
    for name, entry in sorted(catalog["samples"].items()):
        if entry["sample"]["properties"].get("type") != "scroll":
            continue
        volumes = {}
        for volume in entry["volumes"].values():
            if volume.get("properties", {}).get("license", {}).get("name") != "CC BY-NC 4.0":
                continue
            for vol in origins(volume, "ome-zarr"):
                match = re.fullmatch(
                    name + r"/volumes/(202[56]\d{10})-([789]\.\d+)um-1\.2m-\d+keV-masked\.zarr/", vol
                )
                if match:
                    volumes[match[1]] = (vol, float(match[2]))
        for segment in entry["segments"].values():
            for mesh in sorted(set(origins(segment))):
                match = re.fullmatch(
                    name + r"/segments/([\w.-]+)/mesh/\d{14}-on-(\d{14})-([789]\.\d+)um\.tifxyz/", mesh
                )
                if not match or match[1] == EXCLUDED.get(name) or match[2] not in volumes:
                    continue
                vol, pitch = volumes[match[2]]
                if float(match[3]) == pitch:
                    rows.append({"scroll": name, "mesh": mesh, "volume": vol, "voxel_um": pitch})
    return sorted(rows, key=lambda row: row["mesh"])


def inspect(row):
    mesh = row["mesh"]
    query = "?" + urlencode({"list-type": "2", "prefix": mesh, "delimiter": "/", "max-keys": 8})
    data = ElementTree.fromstring(small(query, 12000))
    sizes = {
        x.findtext("{*}Key")[len(mesh) :]: int(x.findtext("{*}Size")) for x in data.findall("{*}Contents")
    }
    sizes = {k: sizes[k] for k in KEYS}
    raw = small(mesh + "meta.json", 32000)
    if len(raw) != sizes["meta.json"]:
        raise ValueError(mesh)
    meta = json.loads(raw)
    return dict(**row, sizes=sizes, format=meta["format"], scale=meta["scale"], meta_sha256=sha(raw))


def inventory():
    path = ROOT / "inventory.json"
    if path.exists():
        raise FileExistsError(path)
    catalog = small("metadata.min.json", 150000)
    opened = gzip.decompress(catalog) if catalog[:2] == b"\x1f\x8b" else catalog
    candidates_list = candidates(json.loads(opened))
    if not 1 <= len(candidates_list) <= 90:
        raise ValueError("Catalog size changed")
    shapes = {}
    for volume in sorted({r["volume"] for r in candidates_list}):
        raw = small(volume + "0/.zarray", 8192)
        shapes[volume] = {"shape_zyx": json.loads(raw)["shape"], "sha256": sha(raw)}
    with ThreadPoolExecutor(max_workers=3) as workers:
        rows = list(workers.map(inspect, candidates_list))
    with path.open("x") as f:
        json.dump(
            {"catalog_sha256": sha(catalog), "volumes": shapes, "rows": rows}, f, indent=2, sort_keys=True
        )
        f.write("\n")
    return rows


def eligible(row):
    return (
        row["format"] == "tifxyz"
        and len(row["scale"]) == 2
        and all(abs(v - 0.05) < 1e-7 for v in row["scale"])
    )


def cost(row):
    return sum(row["sizes"][key] for key in AXES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    rows = inventory() if args.inventory else json.loads((ROOT / "inventory.json").read_text())["rows"]
    for name in sorted({r["scroll"] for r in rows}):
        group = [r for r in rows if r["scroll"] == name]
        costs = sorted(cost(r) for r in group if eligible(r))
        print(
            name,
            "total",
            len(group),
            "eligible",
            len(costs),
            "bytes",
            sum(costs),
            "range",
            costs[:1],
            costs[-1:],
        )
