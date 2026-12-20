"""Pin original chart sidecars and verify native shape using public geometry metadata.

--fetch adds missing sidecars and checks each exact mesh prefix for unrequested
sibling keys. Extra channels are inventoried by name and size only.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from xml.etree import ElementTree

from catalog import KEYS, ROOT, sha, small
from geometry import INVENTORY, local_path, selection

PIN = ROOT / "sidecars.json"


def listing(mesh):
    suffix = "?" + urlencode({"list-type": 2, "prefix": mesh, "delimiter": "/", "max-keys": 24})
    doc = ElementTree.fromstring(small(suffix, 24000))
    if doc.findtext("{*}IsTruncated") != "false" or doc.findtext("{*}Prefix") != mesh:
        raise ValueError("Incomplete public listing")
    files = {
        e.findtext("{*}Key")[len(mesh) :]: int(e.findtext("{*}Size")) for e in doc.findall("{*}Contents")
    }
    prefixes = sorted(e.text[len(mesh) :] for e in doc.findall("{*}CommonPrefixes/{*}Prefix"))
    return {"files": files, "subdirectories": prefixes}


def sidecar(key, path, cap, digest, fetch):
    if path.resolve() != path or not path.is_relative_to(ROOT):
        raise ValueError(f"Unexpected linked path {path}")
    existing = path.exists()
    if not existing and not fetch:
        raise FileNotFoundError(path)
    raw = path.read_bytes() if existing else small(key, cap)
    actual = sha(raw)
    if len(raw) > cap or digest and digest != actual:
        raise ValueError(f"Metadata mismatch at {key}")
    content = json.loads(raw)
    if not existing:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(raw)
    return content, {"key": key, "path": str(path.relative_to(ROOT)), "bytes": len(raw), "sha256": actual}


def chart(row, fetch, prior):
    key = row["mesh"]
    local = local_path(row, "x.tif").with_name("meta.json")
    data, rec = sidecar(key + "meta.json", local, row["sizes"]["meta.json"], row["meta_sha256"], fetch)
    if data["scale"] != row["scale"] or data["format"] != "tifxyz":
        raise ValueError(key)
    inventory = listing(key) if fetch else prior["meshes"][key]["listing"]
    files = inventory["files"]
    if not all(files[name] == row["sizes"][name] for name in KEYS):
        raise ValueError(f"Coordinate inventory changed at {key}")
    return key, {
        "meta": rec,
        "listing": inventory,
        "meta_fields": sorted(data),
        "other_keys": sorted(set(files) - set(KEYS)) + inventory["subdirectories"],
    }


def volume(key, notes, fetch, prior):
    path = ROOT / "volumes" / key.split("/")[0] / key.split("/")[2]
    data, arr = sidecar(key + "0/.zarray", path / "zarray.json", 8192, notes["sha256"], fetch)
    attrs, header = sidecar(
        key + ".zattrs",
        path / "zattrs.json",
        32768,
        prior["volumes"][key]["attrs"]["sha256"] if prior else None,
        fetch,
    )
    ms = attrs["multiscales"][0]
    first = ms["datasets"][0]
    axes = [a["name"] for a in ms["axes"]]
    scale = first["coordinateTransformations"][0]["scale"]
    if (
        axes != list("zyx")
        or first["path"] != "0"
        or scale != [1, 1, 1]
        or data["shape"] != notes["shape_zyx"]
    ):
        raise ValueError(f"Unknown volume coordinates for {key}")
    return {"array": arr, "attrs": header, "axes": axes, "shape_zyx": data["shape"], "scale": scale}


def main(fetch):
    prior = json.loads(PIN.read_text()) if PIN.exists() else None
    if prior is None and not fetch:
        raise FileNotFoundError(PIN)
    rows = selection()
    notes = json.loads(INVENTORY.read_text())["volumes"]
    header = {key: volume(key, notes[key], fetch, prior) for key in sorted({r["volume"] for r in rows})}
    with ThreadPoolExecutor(max_workers=3) as workers:
        jobs = [workers.submit(chart, r, fetch, prior) for r in rows]
        charts = dict(job.result() for job in jobs)
    result = {"volumes": header, "meshes": charts}
    if prior is not None and prior != result:
        raise ValueError("Source listing or metadata changed")
    if prior is None:
        with PIN.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
    print("Pinned charts", len(charts), "volumes", len(header))
    print("Key combinations", Counter(tuple(c["other_keys"]) for c in charts.values()))
    print("Metadata fields", Counter(tuple(c["meta_fields"]) for c in charts.values()))
    print(
        "Sidecar bytes",
        sum(v["attrs"]["bytes"] + v["array"]["bytes"] for v in header.values())
        + sum(c["meta"]["bytes"] for c in charts.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="pin missing metadata and refresh the public key listings"
    )
    main(parser.parse_args().fetch)
