"""A geometry-only proposal for a narrow missing band of a regular XYZ chart.

Inputs are the three measured columns immediately on either side, both ordered
by increasing column. The result contains the missing columns only. A genuine
tear, a switch of layers or a coordinate seam violates this model.
"""

from functools import lru_cache

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import xlogy


@lru_cache(maxsize=16)
def _operators(rows, width):
    """Reuse chart and difference operators across bands of the same shape."""

    def points(cols):
        grid = np.meshgrid(np.arange(rows), cols, indexing="ij")
        return np.stack(grid, axis=-1).reshape(-1, 2)

    end = width + 1
    known = points([-2, -1, 0, end, end + 1, end + 2])
    missing = points(np.arange(1, end))
    origin = known.mean(axis=0)
    scale = np.max(np.abs(known - origin))
    known = (known - origin) / scale
    missing = (missing - origin) / scale

    def design(q):
        # The order-three polyharmonic interpolant in 2D penalizes changes
        # in curvature. Its quadratic null space includes every affine chart.
        r = cdist(q, known)
        x, y = q.T
        return np.column_stack((xlogy(r**4, r), np.ones_like(x), x, y, x * x, x * y, y * y))

    A = design(known)
    system = np.block([[A], [A[:, -6:].T, np.zeros((6, 6))]])
    weights = np.linalg.solve(system.T, design(missing).T).T[:, : len(known)]

    # G measures edge changes. B measures changes of curvature including
    # those at both inner bank nodes. Correction is zero on all anchors.
    G = np.diff(np.eye(width + 2), axis=0)[:, 1:-1]
    B = np.diff(np.eye(width + 4), n=2, axis=0)[:, 2:-2]
    C = np.linalg.solve(np.einsum("ij,ik->jk", B, B), G.T)
    return weights, G, B, C, np.einsum("ij,jk->ik", G, C)


def _length_prior(left, right, width):
    """Blend near-bank edge lengths at their true half-step locations."""
    edges = np.stack((np.diff(left, axis=1), np.diff(right, axis=1)))
    lengths = np.linalg.norm(edges, axis=-1)
    near_l, near_r = lengths[0, :, 1], lengths[1, :, 0]
    t = np.arange(1, width + 2) / (width + 2)
    target = (1 - t) * near_l[:, None] + t * near_r[:, None]

    # A single band can contain both stretched and regular rows. Use half
    # local and half pooled spacing disagreement to limit single-row noise.
    variation = np.mean((lengths[:, :, 1] - lengths[:, :, 0]) ** 2, axis=0)
    spacing = variation + (near_l - near_r) ** 2
    bend = np.mean(np.sum((edges[:, :, 1] - edges[:, :, 0]) ** 2, axis=-1))
    floor = np.finfo(float).eps * np.mean(lengths**2)
    inverse = (spacing + spacing.mean()) * 0.5 / max(bend, floor)
    # Guard against treating equal observed lengths as a rigid constraint.
    return target, np.maximum(inverse, 1 / 256)


def fill(left, right, width, *, refine=True):
    """Return a (rows, width, 3) XYZ array. Set refine=False for the spline alone."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.ndim != 3 or left.shape[1:] != (3, 3) or len(left) < 3:
        raise ValueError("Expected at least three rows of three XYZ nodes per bank")
    if right.shape != left.shape or not np.isfinite([left, right]).all():
        raise ValueError("Both banks must be finite arrays with matching shapes")
    if len(left) > 64:
        raise ValueError("Use a local patch with at most 64 rows per solve")
    if type(width) is not int or not 1 <= width <= 32:
        raise ValueError("Width must be an integer from 1 to 32")
    if np.any(np.linalg.norm(np.diff([left, right], axis=2), axis=-1) == 0):
        raise ValueError("Coincident anchors in a bank")

    weights, G, B, C, D = _operators(len(left), width)
    anchors = np.concatenate([left, right], axis=1).reshape(-1, 3)
    center = anchors.mean(axis=0)
    smooth = np.einsum("ij,jc->ic", weights, anchors - center)
    smooth = smooth.reshape(len(left), width, 3) + center
    if not refine:
        return smooth

    target, inverse = _length_prior(left, right, width)
    initial = np.diff(np.concatenate([left[:, -1:], smooth, right[:, :1]], axis=1), axis=1)
    correction = np.zeros_like(smooth)
    edges = initial
    for _ in range(3):
        # Gauss–Newton in the dual, with one small system per row. Q is
        # the local derivative of length with respect to an edge vector.
        length = np.linalg.norm(edges, axis=-1, keepdims=True)
        Q = np.divide(edges, length, out=np.zeros_like(edges), where=length > 0)
        gram = D * np.einsum("ric,rjc->rij", Q, Q)
        gram += inverse[:, None, None] * np.eye(width + 1)
        rhs = target - np.sum(Q * initial, axis=-1)
        multipliers = np.linalg.solve(gram, rhs[..., None])
        proposal = np.einsum("ij,rjc->ric", C, multipliers * Q)

        # Backtrack per row on the nonlinear energy. Keeping the current
        # iterate is an option if the local linearization was unhelpful.
        fractions = np.array([0.0, 0.25, 0.5, 1.0])[:, None, None, None]
        trials = correction + fractions * (proposal - correction)
        trial_edges = initial + np.einsum("ij,arjc->aric", G, trials)
        curvature = np.einsum("ij,arjc->aric", B, trials)
        residual = np.linalg.norm(trial_edges, axis=-1) - target
        cost = np.sum(residual**2, axis=-1)
        cost += inverse * np.sum(curvature**2, axis=(-2, -1))
        chosen = (np.argmin(cost, axis=0), np.arange(len(left)))
        correction, edges = trials[chosen], trial_edges[chosen]
    return smooth + correction
