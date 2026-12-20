"""Offline re-audit of frozen masked-coordinate experiment, from root of dec19-vesuvius.
Run /usr/bin/python3 -B shape-review/audit.py. No outputs besides stdout.
Uses cv2 TIFF reader + connected components, independently reconstructs
template selection, assignments, scoring and aggregate checks. The independent
screen and fits are checked against the frozen outputs. Only the original
holes use the live survey. None of them have correctness labels.
"""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import xlogy

root = Path("actual-coverage")
test = Path("shape-test")
sys.path.insert(0, "repair")
from footprints import estimate

cv2.setNumThreads(1)


def read(p):
    return json.loads(p.read_text())


def records(p):
    with p.open(newline="") as f:
        yield from csv.DictReader(f)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


for name in ["FIXED", "ENCLOSED", "FOOTPRINTS"]:
    for line in Path("repair", name + ".sha256").read_text().splitlines():
        check, path = line.split("  ")
        assert sha(Path("repair", path)) == check

inv = read(root / "inventory.json")
refs = read(root / "sources.json")
groups = defaultdict(list)
for r in inv["rows"]:
    if (
        r["format"] == "tifxyz"
        and len(r["scale"]) == 2
        and max(abs(v - 0.05) for v in r["scale"]) < 1e-7
    ):
        groups[r["scroll"]].append(r)
items = []
for s in sorted(groups):
    rows = sorted(groups[s], key=lambda r: r["mesh"])
    cost = sum(r["sizes"][c + ".tif"] for c in "xyz" for r in rows)
    items.extend(rows[:: 2 if cost > 10_000_000 else 1])
assert len(items) == 54


def stack(base):
    result = np.stack(
        [cv2.imread(str(base / (c + ".tif")), cv2.IMREAD_UNCHANGED) for c in "xyz"], axis=-1
    )
    assert result.dtype == np.float32
    return result


def maskcode(m):
    return (m.shape, m.tobytes())


def unoriented(m):
    return min(maskcode(np.rot90(t, i)) for t in [m, m.T] for i in range(4))


def acceptable(m):
    if label(m)[1] != 1:
        return False
    for view in m, m.T:
        for row in view:
            ii = np.flatnonzero(row)
            if len(ii) == 0 or ii[-1] - ii[0] + 1 != len(ii):
                return False
    return True


observed = {}
keys = []
arrays = []
healthy = []
dbg = []
steps = []
used = {}
for i, r in enumerate(items):
    s, seg = r["scroll"], r["mesh"].split("/")[2]
    key = (s, seg)
    base = root / "xyz" / s / seg
    keys.append(key)
    assert sha(base / "meta.json") == r["meta_sha256"]
    for c in "xyz":
        name = c + ".tif"
        used[r["mesh"] + name] = sha(base / name)
    q = stack(base)
    arrays.append(q)
    missing = (q == -1).all(2)
    shape = np.array(inv["volumes"][r["volume"]]["shape_zyx"][::-1])
    ok = ((q >= 0) & (q < shape)).all(2)
    healthy.append(bool(np.all(ok | missing)))
    dbg.append("dbg" in seg)
    steps.append(2 / sum(r["scale"]))
    _, _, stats, _ = cv2.connectedComponentsWithStats(missing.astype("uint8"), connectivity=8)
    for x, y, w, h, n in stats[1:].tolist():
        if min(y, x) < 3 or max(h, w) > 9 or y + h + 3 > len(q) or x + w + 3 > q.shape[1]:
            continue
        if (~ok[y - 3 : y + h + 3, x - 3 : x + w + 3]).sum() != n:
            continue
        observed[s, seg, y, x, h, w, n] = (i, missing[y : y + h, x : x + w].copy())
assert used == refs
assert len(set(keys)) == len(keys)
patterns = []
origins = []
frame_info = []
for a in records(root / "gaps.csv"):
    y, x, h, w, n = [int(a[k]) for k in ("top", "left", "height", "width", "missing")]
    i, m = observed.pop((a["scroll"], a["segment"], y, x, h, w, n))
    if max(h, w) <= 5 and acceptable(m):
        patterns.append(m)
        origins.append(i)
        frame_info.append((i, y, x, h, w))
assert not observed
assert len(patterns) == 98
assert [m.astype(int).tolist() for m in patterns] == read(test / "shapes.json")
print(
    "charts",
    Counter(k[0] for k in keys),
    "invalid",
    Counter(keys[i][0] for i in range(54) if not healthy[i]),
)
real = Counter()
for i, m in zip(origins, patterns):
    real[(keys[i][0], healthy[i], dbg[i], not m.all())] += 1
print("source,valid,debug,nonrectangular -> count", sorted(real.items()))
for k, fn in [
    ("all", lambda i, m: True),
    ("nonrect", lambda i, m: not m.all()),
    ("usable", lambda i, m: healthy[i] and not dbg[i]),
    ("usable nonrect", lambda i, m: healthy[i] and not dbg[i] and not m.all()),
]:
    pairs = [(i, m) for i, m in zip(origins, patterns) if fn(i, m)]
    print(
        k,
        len(pairs),
        len({i for i, m in pairs}),
        "charts",
        len({maskcode(m) for i, m in pairs}),
        "exact",
        len({unoriented(m) for i, m in pairs}),
        "up to rotation/reflection",
        sum(int(m.sum()) for i, m in pairs),
        "natural missing",
    )
# Per-patch ledger and independent case selection.
rows = iter(records(test / "gaps.csv"))
cases = []
hist = Counter()
ntile = Counter()
tiles = set()
true_xyz = defaultdict(list)
for i, ((s, seg), q) in enumerate(zip(keys, arrays)):
    if not healthy[i]:
        hist["invalid_charts"] += 1
        continue
    hist["valid_charts"] += 1
    H, W = (d // 11 for d in q.shape[:2])
    full = (q[: 11 * H, : 11 * W, 0] >= 0).reshape(H, 11, W, 11).all((1, 3))
    hist["incomplete"] += int((~full).sum())
    for t, (y0, x0) in enumerate(np.argwhere(full) * 11):
        k = (37 * t + 13 * i) % 98
        m = patterns[k]
        h, w = m.shape
        y, x = int(y0 + 5 - h // 2), int(x0 + 5 - w // 2)
        tile = q[y0 : y0 + 11, x0 : x0 + 11]
        tiles.add(hashlib.sha256(tile.tobytes()).digest())
        ntile[i] += 1
        true_xyz[i].append(q[y : y + h, x : x + w][m])
        triplet = [next(rows) for _ in range(3)]
        for name, a in zip(["arc", "smooth", "sheet"], triplet):
            assert (a["specimen"], a["segment"], a["method"]) == (s, seg, name)
            assert list(map(int, [a["y"], a["x"], a["pattern"], a["n"], a["screen"]])) == [
                y,
                x,
                k,
                int(m.sum()),
                int(triplet[0]["screen"]),
            ]
        cases.append(
            (
                i,
                y,
                x,
                k,
                int(m.sum()),
                int(a["screen"]),
                [
                    [float(a[z]) for a in triplet]
                    for z in ["mae", "max", "n4", "euclidean", "flips"]
                ],
            )
        )
assert next(rows, None) is None
assert dict(hist) == read(test / "counts.json")
print(
    "cases",
    len(cases),
    "distinct tiles",
    len(tiles),
    "charts with no cases",
    [(i, keys[i]) for i in range(54) if healthy[i] and not ntile[i]],
)
I, Y, X, K, N, A, _ = zip(*cases)
I, Y, X, K, N, A = map(np.asarray, (I, Y, X, K, N, A))
A = A.astype(bool)
S = np.array([k[0] for k in keys])[I]
E, MAX, N4, D, F = np.array([r[-1] for r in cases]).transpose(1, 0, 2)
Nonrect = np.array([not m.all() for m in patterns])[K]
O = np.array(origins)[K]
Norm = np.array([h and not d for h, d in zip(healthy, dbg)])
distinct = sorted({maskcode(p) for p in patterns})
Families = np.array([distinct.index(maskcode(m)) for m in patterns])[K]


def dist(index, labels=S, values=E):
    return np.array(
        [
            np.average(values[a], axis=0, weights=N[a])
            for t in np.unique(labels[index])
            for a in [index & (labels == t)]
        ]
    )


def describe(tag, index, labels=S):
    intervals = dist(index, labels)
    ma = intervals.mean(0)
    n4 = N4[index].sum(0).astype(int)
    flips = F[index].sum(0).astype(int)
    print(
        tag,
        index.sum(),
        N[index].sum(),
        np.round(ma, 6),
        "n4",
        n4,
        "flip",
        flips,
        "relative gain%",
        np.round(100 * (1 - ma[2] / ma[:2]), 2),
        "sheet wins by group",
        (intervals[:, :2] > intervals[:, 2:]).sum(0),
        "of",
        len(intervals),
        "by patch",
        (E[index, :2] > E[index, 2:]).sum(0),
    )


All = I >= 0
for tag, index in [
    ("all", All),
    ("screen", A),
    ("flagged", ~A),
    ("nonrect", Nonrect),
    ("rect", ~Nonrect),
    ("strict source+tile", Norm[O] & Norm[I]),
    ("strict nonrect", Norm[O] & Norm[I] & Nonrect),
    ("new specimens", np.isin(S, ["PHerc0800", "PHerc1447"])),
    ("nonPH1447 origin", np.array([k[0] for k in keys])[O] != "PHerc1447"),
]:
    describe(tag, index)
describe("by chart", All, I)
describe("by unique pattern", All, Families)
for s in sorted(set(S)):
    print(
        s,
        "nonrect only",
        np.round(dist(Nonrect & (S == s))[0], 6),
        "strict nonrect",
        np.round(dist(Norm[O] & Norm[I] & Nonrect & (S == s))[0], 6),
        "all worst",
        np.round(MAX[S == s].max(0), 3),
    )
print("pooled", np.average(E, axis=0, weights=N), "Euclidean eq.", dist(All, values=D).mean(0))
for i in sorted(set(I)):
    a = I == i
    result = dist(a)[0]
    if result[0] < result[2] or dbg[i]:
        print("chart reversal or debug", i, keys[i], int(a.sum()), int(N[a].sum()), result)
for g in A, All:
    for j in [
        np.argmax((E[:, 2] - E[:, 0])[g]),
        np.argmax((E[:, 2] - E[:, 1])[g]),
        np.argmax(MAX[g, 2]),
    ]:
        z = np.flatnonzero(g)[j]
        print(
            "screen" if g is A else "all",
            z,
            keys[I[z]],
            Y[z],
            X[z],
            K[z],
            N[z],
            A[z],
            np.round(E[z], 4),
            np.round(MAX[z], 4),
        )

# Natural holes have no ground truth. Verify tool eligibility only; no writes.
from propose import read_chart, survey

count = Counter()
sampled = set()
inspect = set()
guard_fails = Counter()
exceptions = Counter()
for i, (s, seg) in enumerate(keys):
    try:
        chart = read_chart(
            root / "xyz" / s / seg, inv["volumes"][items[i]["volume"]]["shape_zyx"]
        )
        assert healthy[i]
    except ValueError as e:
        exceptions[str(e)] += 1
        assert not healthy[i], (keys[i], str(e))
        continue
    for r in survey(chart):
        if "footprint" in r:
            k = frame_info.index((i, r["row"], r["column"], r["height"], r["width"]))
            assert r["footprint"] == patterns[k].astype(int).tolist()
            sampled.add(k)
            count[(s, dbg[i], not patterns[k].all(), r["status"])] += 1
            if r["status"] == "inspect":
                inspect.add(k)
            if r["status"] == "hold":
                guard_fails.update(r["reasons"])
        else:
            count[("ineligible",)] += 1
print(
    "natural survey by src,debug,nonrect,decision",
    sorted(count.items()),
    "reasons",
    guard_fails,
    "invalid",
    exceptions,
)
assert sampled == {k for k, i in enumerate(origins) if healthy[i]}
print(
    "natural inspect",
    len(inspect),
    "charts",
    len({origins[k] for k in inspect}),
    "sites",
    sum(patterns[k].sum() for k in inspect),
)
print(
    "nonrect inspect charts",
    len({origins[k] for k in inspect if not patterns[k].all()}),
    "sites",
    sum(patterns[k].sum() for k in inspect if not patterns[k].all()),
)
inspect_patterns = np.isin(K, sorted(inspect))
for tag, a in [
    ("inspect template", inspect_patterns),
    ("inspect nonrect in PHerc1447", inspect_patterns & Nonrect & (S == "PHerc1447") & Norm[I]),
    ("all nonrect diff specimen", Nonrect & (S != np.array([a[0] for a in keys])[O])),
]:
    describe(tag, a)
# Distances compare XYZ only within one volume. Include earlier 7 as reference.
for s in sorted(set(S)):
    indices = [i for i in sorted(true_xyz) if keys[i][0] == s]
    assert len({items[i]["volume"] for i in indices}) == 1
    coords = {i: np.concatenate(true_xyz[i]) for i in indices}
    concat = np.concatenate(list(coords.values()))
    duplicate = len(concat) - len(np.unique(concat, axis=0))
    thresholds = np.array([0.001, 1, 5, 10])
    near = np.zeros(4, dtype=int)
    for i in indices:
        rest = np.concatenate([coords[j] for j in indices if i != j])
        d = cKDTree(rest).query(coords[i], distance_upper_bound=11)[0]
        near += (d[:, None] < thresholds).sum(0)
    old = []
    for archive in ["data", "additional"]:
        original = Path(archive, "meshes", s)
        if original.is_dir():
            doc = read(Path(archive, "manifest.json"))
            info = doc["sources" if archive == "data" else "files"][s]
            expected = items[indices[0]]["volume"].split("/")[2].split("-1.2m")[0]
            assert expected in info["x.tif"]["url"]
            for c in "xyz":
                name = c + ".tif"
                assert sha(original / name) == info[name]["sha256"]
            p = stack(original)
            p = p[np.all(p >= 0, axis=-1)]
            d = cKDTree(p).query(concat, distance_upper_bound=11)[0]
            old = (d[:, None] < thresholds).sum(0)
    print(
        s,
        len(concat),
        "exact duplicate hidden",
        duplicate,
        "other-chart hidden <0.001/1/5/10 vox",
        near,
        "prior chart any nodes",
        old,
    )


# Independent vectorized refit. Do not use production solver matrices.
def length(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def unit(v):
    return v / np.maximum(length(v)[..., None], 1e-10)


def dot(a, b):
    return (a * b).sum(-1)


def stencil(mask):
    h, w = mask.shape
    row2 = np.kron(np.diff(np.eye(h), n=2, axis=0), np.eye(w))
    col2 = np.kron(np.eye(h), np.diff(np.eye(w), n=2, axis=0))
    mixed = np.kron(np.diff(np.eye(h), axis=0), np.diff(np.eye(w), axis=0))
    return sum(np.einsum("ki,kj->ij", a, a) for a in [row2, col2, mixed, mixed])


def smooth2(known, m, degree):
    c = np.argwhere(~m) / 10
    d = np.argwhere(m) / 10

    def poly(points):
        a, b = points.T
        return np.stack(
            [a**i * b**j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=-1
        )

    def rbf(x):
        r = cdist(x, c)
        return xlogy(r ** (2 * degree), r)

    polyc = poly(c)
    # Recenter geometry; solve directly for all RHS rather than precompute weights.
    base = known.mean(1, keepdims=True)
    z = np.zeros((polyc.shape[1], polyc.shape[1]))
    system = np.block([[rbf(c), polyc], [polyc.T, z]])
    rhs = np.pad((known - base).transpose(1, 0, 2).reshape(len(c), -1), ((0, len(z)), (0, 0)))
    y = np.einsum("ij,jk->ik", np.hstack([rbf(d), poly(d)]), np.linalg.solve(system, rhs))
    return y.reshape((len(d), len(base), 3)).transpose(1, 0, 2) + base


def lines(grid, m):
    # Each orientation returns weighted Hermite proposals, incident edges
    # and their target lengths. No coordinates from the masked sites read.
    weighted = np.zeros((len(grid), m.sum(), 3))
    weights = np.zeros(m.sum())
    pidx = np.arange(m.size).reshape(m.shape)
    order = np.full(m.shape, -1)
    order[m] = np.arange(m.sum())
    left, right, targets, precisions = [], [], [], []
    axes = []
    for a in range(2):
        axis = np.zeros_like(weighted)
        q, mask, indices, ordinals = (
            (grid, m, pidx, order) if a == 0 else (grid.swapaxes(1, 2), m.T, pidx.T, order.T)
        )
        rows = []
        bends = []
        noise = []
        for r in np.flatnonzero(mask.any(1)):
            selected = ordinals[r, mask[r]]
            u, v = np.flatnonzero(mask[r])[[0, -1]]
            n = len(selected)
            p, b = q[:, r, u - 1], q[:, r, v + 1]
            e = p - q[:, r, u - 2]
            f = q[:, r, u - 2] - q[:, r, u - 3]
            g = q[:, r, v + 2] - b
            h = q[:, r, v + 3] - q[:, r, v + 2]
            chord = b - p

            def tangent(x, y, chord=chord):
                value = (3 * x - y) / 2
                return unit(np.where(length(value)[:, None] > 1e-8, value, chord))

            t1, t2 = tangent(e, f), tangent(g, h)
            theta = np.arccos(np.clip(dot(t1, t2), -1, 1)) / 2
            L = length(chord) * np.where(
                theta > 1e-4, theta / np.maximum(np.sin(theta), 1e-10), 1
            )
            bends.append((dot(f - e, f - e) + dot(h - g, h - g)) / 2)
            le, lf, lg, lh = map(length, (e, f, g, h))
            noise.append((le - lg) ** 2 + ((le - lf) ** 2 + (lg - lh) ** 2) / 2)
            for j, site in enumerate(selected, 1):
                t = j / (n + 1)
                z = (
                    p
                    + (3 * t * t - 2 * t**3) * chord
                    + L[:, None] * ((t - 2 * t * t + t**3) * t1 + (t**3 - t * t) * t2)
                )
                axis[:, site] = z
                weights[site] += 1 / n**2
                weighted[:, site] += z / n**2
            for j in range(1, n + 2):
                left.append(indices[r, u - 2 + j])
                right.append(indices[r, u - 1 + j])
                targets.append(((n + 2 - j) * le + j * lg) / (n + 2))
                rows.append(len(noise) - 1)
        rel = np.maximum(1e-10, np.mean(bends, axis=0)) / np.maximum(
            1e-10, (np.array(noise) + np.mean(noise, axis=0)) / 2
        )
        precisions.append(np.minimum(rel[rows], 256).T / 2)
        axes.append(axis)
    return (
        weighted / weights[None, :, None],
        np.array(left),
        np.array(right),
        np.array(targets).T,
        np.concatenate(precisions, axis=1),
        length(axes[0] - axes[1]).max(axis=1),
    )


def refine2(raw, fill, mask, H, lo, hi, goal, weight):
    U = np.eye(mask.size)[:, mask.ravel()]
    J = U[hi] - U[lo]
    reg = H[np.ix_(mask.ravel(), mask.ravel())]
    fixed = fill.reshape(len(fill), -1, 3)
    old = fixed[:, hi] - fixed[:, lo]
    delta = np.zeros_like(raw)

    def loss(t):
        return (weight * (length(old + J @ t) - goal) ** 2).sum(1) + (t * (reg @ t)).sum((1, 2))

    for _ in range(3):
        direct = unit(old + J @ delta)
        d = (J[None, :, :, None] * direct[:, :, None, :]).reshape(len(fill), len(lo), -1)
        rhs = goal - dot(direct, old)
        wd = d.transpose(0, 2, 1) * weight[:, None, :]
        Q = np.kron(reg, np.eye(3)) + np.einsum("bij,bjk->bik", wd, d)
        z = np.einsum("bij,bj->bi", wd, rhs)[..., None]
        dest = np.linalg.solve(Q, z).reshape(delta.shape)
        previous = delta.copy()
        best = loss(previous)
        for alpha in (0.25, 0.5, 1.0):
            cand = previous + alpha * (dest - previous)
            value = loss(cand)
            chosen = value < best
            best[chosen] = value[chosen]
            delta[chosen] = cand[chosen]
    return raw + delta


def guard(p, disagree, spacing):
    keep = disagree <= spacing / 4
    for ax in (1, 2):
        edge = length(np.diff(p, axis=ax))
        bend = length(np.diff(p, axis=ax, n=2))
        keep &= (
            (edge.min((1, 2)) >= 0.75 * spacing)
            & (edge.max((1, 2)) <= 1.25 * spacing)
            & (bend.max((1, 2)) <= 0.75 * spacing)
        )
    corners = [p[:, :-1, :-1], p[:, :-1, 1:], p[:, 1:, 1:], p[:, 1:, :-1]]
    dirs = np.stack(
        [np.cross(corners[(i + 1) % 4] - c, corners[i - 1] - c) for i, c in enumerate(corners)]
    )
    keep &= length(dirs).min((0, 2, 3)) >= 0.4 * spacing**2
    keep &= dot(unit(dirs[:2]), unit(dirs[2:])).min((0, 2, 3)) > 0.5
    return keep


def normals2(p, m):
    y, x = np.where(m)
    return unit(np.cross(p[:, y, x + 1] - p[:, y, x - 1], p[:, y + 1, x] - p[:, y - 1, x]))


baselines = ["arc", "smooth", "sheet", "thin", "bend"]
site_labels = np.repeat(np.arange(len(cases)), N)
site_error = np.full((len(site_labels), len(baselines)), np.nan)
PER = np.full((5, len(cases), len(baselines)), np.nan)
starts = np.cumsum(N) - N
screen2 = np.zeros(len(cases), bool)
screen32 = np.zeros(len(cases), bool)
samples = 0
for family in np.unique(Families):
    members = np.flatnonzero(Families == family)
    tight = patterns[K[members[0]]]
    h, w = tight.shape
    m = np.pad(tight, 3)
    H = stencil(m)
    o = m.ravel()
    mat = -np.linalg.solve(H[o][:, o], H[o][:, ~o])
    for start in range(0, len(members), 256):
        idx = members[start : start + 256]
        frame = np.stack(
            [arrays[I[j]][Y[j] - 3 : Y[j] + h + 3, X[j] - 3 : X[j] + w + 3] for j in idx]
        ).astype(float)
        target = frame[:, m]
        expected = normals2(frame, m)
        assert length(expected).min() > 0.99
        trial = frame.copy()
        trial[:, m] = np.nan
        obs = trial[:, ~m]
        arc, lo, hi, goal, weight, disagree = lines(trial, m)
        raw = smooth2(obs, m, 2)
        thin = smooth2(obs, m, 1)
        bend = mat @ obs
        trial[:, m] = raw
        sheet = refine2(raw, trial, m, H, lo, hi, goal, weight)
        trial[:, m] = sheet
        step = np.array(steps)[I[idx]]
        screen2[idx] = guard(trial, disagree, step)
        screen32[idx] = guard(trial.astype("f4").astype(float), disagree, step)
        if start == 0:
            for j in {0, len(idx) - 1}:
                damaged = frame[j].copy()
                damaged[m] = np.nan
                output, reasons = estimate(damaged, tight, step[j])
                assert (not reasons) == bool(A[idx[j]])
                damaged[m] = 1e30
                check, check_reasons = estimate(damaged, tight, step[j])
                assert reasons == check_reasons
                for method, p in zip(baselines, [arc, raw, sheet]):
                    assert np.array_equal(output[method], check[method])
                    assert np.array_equal(output[method][~tight], frame[j, 3:-3, 3:-3][~tight])
                    assert np.allclose(output[method][tight], p[j], rtol=0, atol=3e-7)
                samples += 1
        for a, p in enumerate([arc, raw, sheet, thin, bend]):
            trial[:, m] = p
            err = np.abs(dot(p - target, expected))
            assert np.isfinite(err).all()
            flips = (dot(normals2(trial, m), expected) <= 0).sum(1)
            s_idx = starts[idx, None] + np.arange(m.sum())
            site_error[s_idx, a] = err
            PER[:, idx, a] = np.stack(
                [err.mean(1), err.max(1), (err >= 4).sum(1), length(p - target).mean(1), flips]
            )
print(
    "sentinel checks",
    samples,
    "screen deltas",
    np.count_nonzero(A != screen2),
    "float32 screening deltas",
    np.count_nonzero(A != screen32),
)
assert np.array_equal(A, screen2)
deltas = np.abs(PER[:, :, :3] - np.stack([E, MAX, N4, D, F])).max(1)
print("max discrepancy vs patch ledger (columns arc, smooth, sheet)", deltas)
assert deltas.max() < 3e-7
for tag, idx in [
    ("all", All),
    ("nonrect", Nonrect),
    ("strict nonrect", Norm[O] & Norm[I] & Nonrect),
    ("screen", A),
    ("flagged", ~A),
]:
    print(
        tag,
        baselines,
        "MAE",
        dist(idx, values=PER[0]).mean(0),
        "n4",
        PER[2, idx].sum(0).astype(int),
        "flips",
        PER[4, idx].sum(0).astype(int),
    )
checks = set()
for a in records(test / "summary.csv"):
    name = a["specimen"], a["group"], a["method"]
    assert name not in checks
    checks.add(name)
    s, g, z = name
    m = baselines.index(z)
    subset = (S == s) & {"all": All, "screen": A, "flagged": ~A}[g]
    pts = site_error[subset[site_labels], m]
    mean, peak, tail, distance, flips = PER[:, subset, m]
    dif = mean - PER[0, subset, 0]
    expected = np.array(
        [
            subset.sum(),
            len(pts),
            pts.mean(),
            np.percentile(pts, 95),
            peak.max(),
            tail.sum(),
            np.average(distance, weights=N[subset]),
            flips.sum(),
            (dif < 0).sum(),
            (dif > 0).sum(),
        ]
    )
    actual = np.array(
        [
            float(a[k])
            for k in [
                "cases",
                "sites",
                "mae",
                "p95",
                "max",
                "n4",
                "euclid",
                "flips",
                "better",
                "worse",
            ]
        ]
    )
    assert np.allclose(expected, actual, atol=3e-7, rtol=0), (name, actual, expected)
assert len(checks) == 45
print("verified", len(checks), "summary rows incl. p95 and paired wins")
