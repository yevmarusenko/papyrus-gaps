"""Use a measured frame and local edge spacing to fill a short internal hole."""

from functools import lru_cache

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import xlogy

from crossing import controls, norm
from sheet import fill


@lru_cache(maxsize=20)
def basis(h, w, order=3, pad=3):
    rows, cols = h + pad * 2, w + pad * 2
    blank = np.zeros((rows, cols), bool)
    blank[pad : pad + h, pad : pad + w] = True
    points = np.indices((rows, cols)).reshape(2, -1).T
    points = (points - points.mean(0)) / max(rows, cols)
    q = points[~blank.ravel()]
    x, y = points.T
    trend = np.stack([x**a * y ** (z - a) for z in range(order) for a in range(z + 1)], axis=1)
    dist = cdist(points, q)
    design = np.column_stack((xlogy(dist ** (2 * (order - 1)), dist), trend))
    k = trend.shape[1]
    system = np.vstack(
        (design[~blank.ravel()], np.column_stack((trend[~blank.ravel()].T, np.zeros((k, k)))))
    )
    weight = np.linalg.solve(system.T, design[blank.ravel()].T).T[:, : len(q)]
    p = h * w
    values = np.zeros(blank.shape + (p,))
    values[blank] = np.eye(p)
    D = []
    P = []
    for v in (values, values.transpose(1, 0, 2)):
        e = np.diff(v[pad:-pad], axis=1)
        D.append(e[:, pad - 1 : -pad + 1].reshape(-1, p))
        P.append(np.diff(e, axis=1)[:, pad - 2 : len(e[0]) - pad + 1].reshape(-1, p))
    # Include a mixed derivative penalty. An offset in a single site contributes
    # to four adjacent cell gradients.
    mixed = np.diff(np.diff(values, axis=1), axis=0)[
        pad - 1 : -pad + 1, pad - 1 : -pad + 1
    ].reshape(-1, p)
    B = np.concatenate([*P, np.sqrt(2) * mixed])
    G = np.concatenate(D)
    return blank, weight, G, np.einsum("ij,ik->jk", B, B)


def fit(frame, order=3, iterations=3, weight=0.5):
    """Complete a rectangle from the three sampled rows and columns around it.

    Only the frame is observed. Interior values can be sentinels, NaNs or
    missing ground truth. Fitting is in XYZ and commutes with rigid motion.
    """
    q = np.asarray(frame, float)
    if q.ndim != 3 or q.shape[-1] != 3 or not 7 <= q.shape[0] <= 11 or not 7 <= q.shape[1] <= 11:
        raise ValueError("Expected a 1–5 by 1–5 hole and a three-node frame")
    h, w = q.shape[0] - 6, q.shape[1] - 6
    blank, W, G, bend = basis(h, w, order)
    anchors = q[~blank]
    if not np.isfinite(anchors).all():
        raise ValueError("Incomplete measurement frame")
    center = anchors.mean(0)
    raw = np.einsum("ij,jc->ic", W, anchors - center) + center
    if iterations == 0:
        return raw.reshape(h, w, 3)
    surface = q.copy()
    surface[blank] = raw
    targets = []
    certainty = []
    start = []
    for strip in (surface, surface.transpose(1, 0, 2)):
        s = strip[3:-3]
        d = np.diff(s, axis=1)
        m = norm(d)
        if np.any(m[:, [0, 1, -2, -1]] < 1.0e-8):
            raise ValueError("Degenerate bank")
        n = len(d[0]) - 4
        u = np.arange(1, n + 1) / (n + 1)
        goal = m[:, 1:2] * (1 - u) + m[:, -2:-1] * u
        noise = (m[:, 1] - m[:, -2]) ** 2 + 0.5 * (
            (m[:, 0] - m[:, 1]) ** 2 + (m[:, -2] - m[:, -1]) ** 2
        )
        turn = 0.5 * (norm(d[:, 0] - d[:, 1]) ** 2 + norm(d[:, -1] - d[:, -2]) ** 2)
        precision = max(turn.mean(), 1.0e-10) / np.maximum(0.5 * (noise + noise.mean()), 1.0e-10)
        targets.append(goal.ravel())
        certainty.append(np.repeat(np.minimum(precision, 256.0) * weight, n))
        start.append(d[:, 2:-2].reshape(-1, 3))
    goal = np.concatenate(targets)
    precision = np.concatenate(certainty)
    old = np.concatenate(start)
    reg = np.kron(bend, np.eye(3))
    delta = np.zeros_like(raw)
    for _ in range(iterations):
        edges = old + np.einsum("ij,jc->ic", G, delta)
        unit = edges / np.maximum(norm(edges)[:, None], 1.0e-10)
        J = (G[:, :, None] * unit[:, None]).reshape(len(G), -1)
        rhs = goal - np.sum(old * unit, axis=1)
        A = reg + np.einsum("ej,ek,e->jk", J, J, precision)
        b = np.einsum("ej,e,e->j", J, rhs, precision)
        trial = np.linalg.solve(A, b).reshape(-1, 3)
        possible = delta + np.array([0.0, 0.25, 0.5, 1.0])[:, None, None] * (trial - delta)
        residual = norm(old + np.einsum("ij,kjc->kic", G, possible)) - goal
        energies = (residual**2 * precision).sum(axis=1)
        energies += np.einsum("qia,ij,qja->q", possible, bend, possible)
        delta = possible[np.argmin(energies)]
    return (raw + delta).reshape(h, w, 3)


def directions(frame):
    out = []
    for tile in (frame, frame.transpose(1, 0, 2)):
        width = tile.shape[1] - 6
        left, right = tile[3:-3, :3], tile[3:-3, -3:]
        methods = controls(left, right, width)
        if len(left) >= 3:
            methods["spacing"] = fill(left, right, width)
        out.append(methods)
    return out[0], {k: v.transpose(1, 0, 2) for k, v in out[1].items()}


@lru_cache(maxsize=10)
def biharmonic_weights(h, w):
    """Uniform lattice approximation to zero bi-Laplacian in the hole."""
    r, c = h + 6, w + 6
    mask = np.zeros((r, c), bool)
    mask[3:-3, 3:-3] = True
    J = np.eye(r * c).reshape((r, c, -1))

    def laplace(x):
        u = np.diff(x, n=2, axis=0)[:, 1:-1]
        v = np.diff(x, n=2, axis=1)[1:-1, :]
        return u + v

    M = laplace(laplace(J))[1:-1, 1:-1].reshape(h * w, -1)
    A = M[:, mask.ravel()]
    return mask, -np.linalg.solve(A, M[:, ~mask.ravel()])


def screen(frame, proposals, step):
    """Whole-hole geometry guard. A passing patch still needs visual review."""
    reasons = []
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Step must be a positive spacing")
    if norm(proposals["row_arc"] - proposals["col_arc"]).max() > 0.25 * step:
        reasons.append("Horizontal and vertical arc proposals disagree")
    p = np.array(frame, dtype=float, copy=True)
    p[3:-3, 3:-3] = proposals["sheet"]
    if not np.isfinite(p).all():
        raise ValueError("The completed chart contains non-finite coordinates")
    # Parallel or flipped tangents can pass both single-axis edge tests.
    # Evaluate both triangulations to avoid a diagonal preference.
    nw, ne = p[:-1, :-1], p[:-1, 1:]
    sw, se = p[1:, :-1], p[1:, 1:]
    u = np.cross(ne - nw, sw - nw)
    v = np.cross(sw - se, ne - se)
    a = np.cross(se - ne, nw - ne)
    b = np.cross(nw - sw, se - sw)
    if np.any(norm(np.stack((u, v, a, b))) < 0.4 * step**2):
        reasons.append("Small cell area")
    if any(np.any(np.sum(x * y, axis=-1) <= 0.5 * norm(x) * norm(y)) for x, y in ((u, v), (a, b))):
        reasons.append("Inconsistent triangle orientation")
    for ax in (0, 1):
        d = np.diff(p, axis=ax)
        dist = norm(d) / step
        if np.any(dist < 0.75) or np.any(dist > 1.25):
            reasons.append(f"Unusual edge lengths on axis {ax}")
        if np.any(norm(np.diff(d, axis=ax)) > 0.75 * step):
            reasons.append(f"Strong local bend on axis {ax}")
    return reasons


def candidates(frame):
    q = np.asarray(frame, dtype=float)
    hor, vert = directions(q)
    answer = {k: (hor[k] + vert[k]) / 2 for k in hor if k in vert}
    mask, M = biharmonic_weights(len(q) - 6, len(q[0]) - 6)
    biharmonic = np.einsum("ij,jc->ic", M, q[~mask]).reshape(len(q) - 6, len(q[0]) - 6, 3)
    answer.update(
        biharmonic=biharmonic,
        row_arc=hor["arc"],
        col_arc=vert["arc"],
        thin=fit(q, 2, 0),
        smooth=fit(q, 3, 0),
        sheet=fit(q),
    )
    return answer
