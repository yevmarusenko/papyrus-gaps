"""Propose a short crossing, keeping measured anchors out of the output.

A repair is a hypothesis about an interrupted trace on a single continuous
sheet. Never automatically join pieces that could lie on different windings.
CT coordinates are local, in level-zero voxels, with volume[z,y,x].
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from sheet import fill


def dot(x, y):
    return np.sum(x * y, axis=-1)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-10)


def normals(p):
    return unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))


def sample(ct, p):
    if ct.ndim != 3 or not ct.size:
        raise ValueError("A nonempty ZYX volume is required")
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > np.asarray(ct.shape[::-1]) - 1):
        raise ValueError("The scan needs a larger margin")
    v = map_coordinates(ct, np.moveaxis(p[..., ::-1], -1, 0), order=1, prefilter=False, output=float)
    if not np.isfinite(v).all():
        raise ValueError("CT contains missing observations")
    return v


def controls(left, right, width):
    """One-dimensional baselines, using the same observed coordinates."""
    length = width + 1
    t = np.arange(1, length)[None, :, None] / length
    a, b = left[:, -1:], right[:, :1]
    v, w = a - left[:, -2:-1], right[:, 1:2] - b
    chord = b - a
    linear = a + t * chord

    def cubic(u, z):
        return linear + t * (1 - t) * ((1 - t) * (length * u - chord) - t * (length * z - chord))

    def smooth(u):
        return 0.85 * gaussian_filter1d(u, 0.85, axis=0, mode="nearest") + 0.15 * chord / length

    # An independent vectorized evaluation of the three-point circular
    # Hermite rule in tifxyz-doctor 1.0, before any of its cleanup passes.
    # See https://github.com/stephen-side/tifxyz-doctor/blob/main/tifxyz_doctor/heal.py
    entering = v + 0.5 * (v - left[:, 1:2] + left[:, :1])
    exiting = w + 0.5 * (w - right[:, 2:] + right[:, 1:2])
    first = np.where(norm(entering)[..., None] > 1.0e-8, unit(entering), unit(chord))
    last = np.where(norm(exiting)[..., None] > 1.0e-8, unit(exiting), unit(chord))
    half = 0.5 * np.arccos(np.clip(dot(first, last), -1.0, 1.0))
    factor = np.where(half > 1.0e-4, 1 / np.sinc(half / np.pi), 1.0)
    speed = (norm(chord) * factor / length)[..., None]
    arc = cubic(speed * first, speed * last)
    x = [-2, -1, 0, length, length + 1, length + 2]
    spline = CubicSpline(x, np.concatenate((left, right), axis=1), bc_type="natural", axis=1)
    return {
        "linear": linear,
        "arc": arc,
        "hermite": cubic(v, w),
        "natural": spline(np.arange(1, length)),
        "regularized": cubic(smooth(v), smooth(w)),
    }


def consistent(left, right, width, step):
    """Check the two secants and the end-to-end distance for each row."""
    a, b = left[:, -1], right[:, 0]
    chord = b - a
    v, w = unit(a - left[:, -2]), unit(right[:, 1] - b)
    ratio = norm(chord) / ((width + 1) * step)
    return (
        (ratio >= 0.75)
        & (ratio <= 1.30)
        & (dot(v, unit(chord)) >= 0.8)
        & (dot(w, unit(chord)) >= 0.8)
        & (dot(v, w) >= 0.28)
    )


def screening(left, right, proposal, arc, step):
    """Mark every site for review if it lies outside a local geometry check.

    Each row is considered as a whole. A pass is not evidence of sheet identity.
    """
    if step <= 0 or not np.isfinite(step):
        raise ValueError("Expected a positive step")
    all_nodes = np.concatenate((left, proposal, right), axis=1)
    ok = consistent(left, right, proposal.shape[1], step)
    for ax in (0, 1):
        edge = np.diff(all_nodes, axis=ax)
        length = norm(edge) / step
        pitch_ok = (length >= 0.8) & (length <= 1.2)
        bend_ok = norm(np.diff(edge, axis=ax)) <= 0.75 * step
        for mask in (pitch_ok, bend_ok):
            bad = ~mask.all(axis=1)
            for k in range(len(ok) - len(bad) + 1):
                ok[k : k + len(bad)] &= ~bad
    ok &= norm(proposal - arc).max(axis=1) <= step / 5
    return ok


@dataclass
class Suggestion:
    surface: np.ndarray
    controls: dict
    risk: np.ndarray
    geometry_risk: np.ndarray
    scan_penalty: np.ndarray
    offset: np.ndarray
    supported: np.ndarray
    motion: np.ndarray


def scan_test(ct, left, xyz, right, sub=12):
    """Test a trace against local CT without assuming a fixed grey level.

    A small image ribbon along each crossing records residual motion in the
    surface-normal direction. Compare image gradients only inside a ribbon.
    Average both directions by forcing integrated drift to vanish at each
    bank. The geometry-only proposal is always retained separately.
    """
    length = xyz.shape[1] + 1
    inner = slice(sub, length * sub, sub)
    nodes = np.concatenate([left, xyz, right], axis=1)
    x = np.linspace(0, length, length * sub + 1)
    p = CubicSpline(np.arange(-2, length + 3), nodes, axis=1, bc_type="natural")(x)
    n = normals(p)
    if np.any(norm(n) < 0.99):
        raise ValueError("A degenerate grid has no reliable normal")
    tangent = unit(np.gradient(p, axis=1))
    sideways = unit(np.cross(n, tangent))
    # 7 samples on the cross track and 17 along the normal.
    z = np.arange(-8, 9)
    ribbon = p[:, :, None] + sideways[:, :, None] * np.arange(-6, 7, 2)[:, None]
    values = sample(ct, ribbon[:, :, :, None] + z[:, None] * n[:, :, None, None])
    ds = norm(np.diff(p, axis=1))
    step = float(np.median(ds))
    if not np.isfinite(step) or not 0.1 < step < 20:
        raise ValueError("Incompatible CT sample scale")
    v = gaussian_filter(values, (0, 1.35 / step, 0.75, 1.35), mode="nearest")
    forward = np.gradient(v, axis=1) / step
    inward = np.gradient(v, axis=3)
    kernel = np.exp(-0.5 * (z / 4.0) ** 2)

    def smooth(field):
        return gaussian_filter1d(
            np.einsum("ijkl,l->ijk", field, kernel).mean(axis=-1), 10.0 / step, axis=1, mode="nearest"
        )

    xx, xz, zz = smooth(forward**2), smooth(forward * inward), smooth(inward**2)
    # Relative gradient orientation stays bounded in locally isotropic noise.
    energy = xx + zz
    slope = np.divide(-xz, energy, out=np.zeros_like(xz), where=energy > 1e-9)
    delta = 0.5 * (slope[:, 1:] + slope[:, :-1]) * ds
    delta -= np.mean(delta, axis=1, keepdims=True)
    motion = np.pad(np.cumsum(delta, axis=1), ((0, 0), (1, 0)))
    motion = gaussian_filter1d(motion, 0.9, axis=0, mode="nearest")
    # A dark path or a path with no intensity contrast deserves inspection.
    # Scale against the scan and measured banks. Low score is a warning and
    # cannot determine anatomical layer identity, even with good contrast.
    core = np.max(v[:, :, :, 5:12].mean(axis=2), axis=-1)
    low = np.quantile(values, 0.05)
    bank = np.median(core[:, [0, -1]])
    strength = np.clip((core - low) / max(bank - low, 1e-8), 0.0, 1.0)
    support = np.minimum.reduce(
        [
            strength[:, inner],
            strength[:, sub // 2 : length * sub : sub][:, :-1],
            strength[:, sub // 2 : length * sub : sub][:, 1:],
        ]
    )
    return motion[:, inner], n[:, inner], support


def propose(ct, left, right, width):
    left, right = np.asarray(left, float), np.asarray(right, float)
    if not 3 <= len(left) <= 64 or type(width) is not int or not 1 <= width <= 8:
        raise ValueError("Use 3 to 64 rows and a width of 1 to 8 nodes")
    base = fill(left, right, width)
    checks = controls(left, right, width)
    raw = fill(left, right, width, refine=False)
    checks.update(polyharmonic=raw, spacing=base)
    motion, n, support = scan_test(ct, left, base, right)
    # Experimental CT ablation only. Keep the spacing fit as primary.
    offset = 0.5 * np.tanh(motion / 8)
    surface = base + n * offset[..., None]
    geometry = norm(raw - checks["natural"])
    scan = 0.15 * np.abs(motion) + 2 * np.maximum(0.0, 0.65 - support)
    risk = geometry + scan
    return Suggestion(surface, checks, risk, geometry, scan, offset, support, motion)
