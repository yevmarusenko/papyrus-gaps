"""Fit only unknown sites in a small, connected gap with an intact frame.

A single measured point inside the bounding rectangle remains a constraint.
All values in that frame are expressed in native XYZ voxels.
"""

from functools import lru_cache

import numpy as np
from scipy.ndimage import label
from scipy.spatial.distance import cdist
from scipy.special import xlogy

from crossing import norm, unit
from enclosure import screen


def footprint(pattern):
    """Validate a tight bounding mask with at most one interval per axis line."""
    m = np.asarray(pattern)
    if m.ndim != 2 or m.dtype != np.bool_ or min(m.shape) < 1 or max(m.shape) > 5:
        raise ValueError("Use a boolean mask of at most 5 × 5 sites")
    if label(m)[1] != 1:
        raise ValueError("Expected one four-connected component")
    for grid in (m, m.T):
        padded = np.pad(grid, ((0, 0), (1, 1)), constant_values=False)
        if np.any((padded[:, 1:] != padded[:, :-1]).sum(axis=1) != 2):
            raise ValueError("Every row and column must intersect one unbroken interval")
    return tuple(tuple(bool(v) for v in row) for row in m)


@lru_cache(maxsize=96)
def operators(pattern):
    m = np.asarray(pattern, bool)
    mask = np.pad(m, 3)
    k = int(mask.sum())
    coords = np.indices(mask.shape).reshape(2, -1).T
    y, x = ((coords - coords.mean(0)) / max(mask.shape)).T
    poly = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    known = ~mask.ravel()
    dist = cdist(coords, coords[known]) / max(mask.shape)
    design = np.column_stack((xlogy(dist**4, dist), poly))
    system = np.vstack((design[known], np.column_stack((poly[known].T, np.zeros((6, 6))))))
    W = np.linalg.solve(system.T, design[~known].T).T[:, : known.sum()]
    shifts = np.zeros((*mask.shape, k))
    shifts[mask] = np.eye(k)
    d2 = [np.diff(shifts, n=2, axis=a).reshape(-1, k) for a in (0, 1)]
    mixed = np.diff(np.diff(shifts, axis=1), axis=0).reshape(-1, k)
    B = sum(np.einsum("ij,ik->jk", dt, dt) for dt in d2)
    B += 2 * np.einsum("ij,ik->jk", mixed, mixed)
    lines = []
    for given, area in ((mask, shifts), (mask.T, shifts.transpose(1, 0, 2))):
        rows, cols = np.nonzero(given)
        start = np.argmax(given[3:-3], axis=1)
        count = given[3:-3].sum(axis=1)
        ix = np.arange(len(start)) + 3
        banks = (
            ix[:, None],
            np.column_stack([start[:, None] + [-3, -2, -1], (start + count)[:, None] + [0, 1, 2]]),
        )
        incident = given[:, 1:] | given[:, :-1]
        r, c = np.nonzero(incident)
        frac = (c - start[r - 3] + 2) / (count[r - 3] + 2)
        G = np.diff(area, axis=1)[incident]
        t = (cols - start[rows - 3] + 1) / (count[rows - 3] + 1)
        lines.append((banks, incident, r - 3, frac, G, rows, cols, t, count))
    return mask, W, B, lines


def measurements(grid, info):
    banks, incident, which, frac, G, rows, cols, t, count = info
    far_l, near_l, p, q, near_r, far_r = grid[banks].transpose(1, 0, 2)
    a, b = p - near_l, near_l - far_l
    c, d = near_r - q, far_r - near_r
    la, lb, lc, ld = map(norm, (a, b, c, d))
    if np.min([la, lb, lc, ld]) < 1.0e-8:
        raise ValueError("Coincident frame sites")
    noise = (la - lc) ** 2 + 0.5 * ((la - lb) ** 2 + (lc - ld) ** 2)
    turn = 0.5 * (norm(a - b) ** 2 + norm(d - c) ** 2)
    reliability = max(turn.mean(), 1.0e-10) / np.maximum(0.5 * (noise + noise.mean()), 1.0e-10)
    lengths = la[which] * (1 - frac) + lc[which] * frac
    confidence = 0.5 * np.minimum(reliability[which], 256.0)
    edges = np.diff(grid, axis=1)[incident]
    # Circular Hermite formula before the two-axis combination. Shorter
    # spans get greater weight at sites with unequal run lengths.
    chord = q - p
    slope_l = a + 0.5 * (a - b)
    slope_r = c + 0.5 * (c - d)
    u = np.where((norm(slope_l) > 1.0e-8)[:, None], unit(slope_l), unit(chord))
    v = np.where((norm(slope_r) > 1.0e-8)[:, None], unit(slope_r), unit(chord))
    half = 0.5 * np.arccos(np.clip(np.sum(u * v, axis=-1), -1.0, 1.0))
    L = (norm(chord) * np.where(half > 1.0e-4, 1 / np.sinc(half / np.pi), 1.0))[:, None]
    i = rows - 3
    t = t[:, None]
    arc = (
        p[i]
        + t * (q[i] - p[i])
        + t * (1 - t) * ((1 - t) * (L * u - chord)[i] - t * (L * v - chord)[i])
    )
    w = np.zeros(grid.shape[:2])
    w[rows, cols] = 1.0 / count[i] ** 2
    out = grid.copy()
    out[rows, cols] = arc
    return (edges, G, lengths, confidence), out, w


def refine(raw, B, geometry):
    # B penalizes changes to the discrete curvature of the interpolated surface.
    old, G, goal, precision = map(np.concatenate, zip(*geometry))
    reg = np.kron(B, np.eye(3))
    delta = np.zeros_like(raw)
    for _ in range(3):
        direction = unit(old + np.einsum("ij,jc->ic", G, delta))
        J = (G[:, :, None] * direction[:, None]).reshape(len(G), -1)
        rhs = goal - np.sum(old * direction, axis=1)
        A = reg + np.einsum("ej,ek,e->jk", J, J, precision)
        b = np.einsum("ej,e,e->j", J, rhs, precision)
        trial = np.linalg.solve(A, b).reshape(-1, 3)
        possible = delta + np.array([0.0, 0.25, 0.5, 1.0])[:, None, None] * (trial - delta)
        residual = norm(old + np.einsum("ij,qjc->qic", G, possible)) - goal
        energy = (residual**2 * precision).sum(axis=1)
        energy += np.einsum("qia,ij,qja->q", possible, B, possible)
        delta = possible[np.argmin(energy)]
    return raw + delta


def estimate(frame, missing, step=20.0):
    """Use the intact three-node frame, plus every observed interior anchor.

    The return values include original coordinates at measured sites. Only
    the boolean missing mask is predicted. Hidden coordinates are ignored.
    """
    mask, W, B, lines = operators(footprint(missing))
    grid = np.array(frame, dtype=float, copy=True)
    if grid.shape != (*mask.shape, 3):
        raise ValueError("Supply exactly three border nodes at every side of the gap")
    anchors = grid[~mask]
    if not np.isfinite(anchors).all() or np.any(anchors < 0):
        raise ValueError("Incomplete measured frame or interior")
    center = anchors.mean(0)
    raw = np.einsum("ij,jc->ic", W, anchors - center) + center
    grid[mask] = raw
    geo1, row, w1 = measurements(grid, lines[0])
    geo2, col, w2 = measurements(grid.transpose(1, 0, 2), lines[1])
    col, w2 = col.transpose(1, 0, 2), w2.T
    arc = grid.copy()
    t = (w1[mask] / (w1[mask] + w2[mask]))[:, None]
    arc[mask] = t * row[mask] + (1 - t) * col[mask]
    result = grid.copy()
    result[mask] = refine(raw, B, [geo1, geo2])
    data = {"sheet": result, "smooth": grid, "arc": arc, "row_arc": row, "col_arc": col}
    options = {k: q[3:-3, 3:-3].copy() for k, q in data.items()}
    if not all(np.isfinite(v).all() for v in options.values()):
        raise ValueError("Non-finite reconstruction")
    return options, screen(grid, options, step)
