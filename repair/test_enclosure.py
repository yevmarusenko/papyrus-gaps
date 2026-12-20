"""Independent checks for the enclosed-hole repair and its evaluation."""

import unittest

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import laplace

from crossing import norm
from enclosure import basis, candidates, fit, screen
from holes_benchmark import inspect


def tile(h=3, w=3, curved=True):
    y, x = np.indices((h + 6, w + 6), dtype=float)
    depth = 8 * np.sin(x / 3 - 0.4 * y) + 0.14 * y * y if curved else 0
    return np.stack((20 * x + 500, 20 * y + 500, 20 + 0 * x + depth), axis=-1)


class EnclosureTest(unittest.TestCase):
    def test_no_access_to_original(self):
        original = tile(5, 5)
        saved = original.copy()
        expected = candidates(original)
        reasons = screen(original, expected, 20)
        np.testing.assert_array_equal(original, saved)
        for v in [0, -1, np.nan, 1e6]:
            copy = original.copy()
            copy[3:-3, 3:-3] = v
            options = candidates(copy)
            self.assertEqual(reasons, screen(copy, options, 20))
            for method in options:
                np.testing.assert_array_equal(options[method], expected[method])

    def test_planar_exact(self):
        for h, w in [(1, 1), (2, 4), (3, 3), (5, 5), (1, 5), (4, 3)]:
            with self.subTest(shape=(h, w)):
                q = tile(h, w, False)
                for m, p in candidates(q).items():
                    np.testing.assert_allclose(p, q[3:-3, 3:-3], atol=1e-8, rtol=0, err_msg=m)
                self.assertFalse(screen(q, candidates(q), 20))

    def test_grid_equivariance(self):
        q = tile(3, 5)
        ref = fit(q)
        for k in range(4):
            for transform in (lambda x: x, lambda x: x[::-1]):
                other = np.rot90(transform(q), k)
                np.testing.assert_allclose(
                    fit(other), np.rot90(transform(ref), k), atol=1.0e-6, rtol=0
                )
                self.assertEqual(
                    set(screen(q, candidates(q), 20)), set(screen(other, candidates(other), 20))
                )

    def test_world_equivariance(self):
        q = tile(5, 5)
        rot = np.linalg.qr(np.random.default_rng(206).normal(size=(3, 3)))[0]

        def move(x):
            return 3.75 * x @ rot + [5, 40, 9000]

        np.testing.assert_allclose(fit(move(q)), move(fit(q)), atol=2.0e-6, rtol=0)

    def test_known_quadratic(self):
        q = tile(5, 3, False)
        a, b = np.indices(q.shape[:2], dtype=float)
        q[..., 2] = a * a - 0.55 * a * b + 0.3 * b * b
        np.testing.assert_allclose(fit(q, iterations=0), q[3:-3, 3:-3], atol=1e-8, rtol=0)

    def test_thin_plate_scipy(self):
        q = tile(5, 5)
        yy, xx = np.indices(q.shape[:2], dtype=float)
        nodes = np.stack((xx, yy), axis=-1)
        mask = np.zeros_like(xx, bool)
        mask[3:-3, 3:-3] = True
        coef = RBFInterpolator(nodes[~mask], q[~mask], kernel="thin_plate_spline")
        np.testing.assert_allclose(
            candidates(q)["thin"].reshape(-1, 3), coef(nodes[mask]), rtol=0, atol=1e-8
        )

    def test_bilaplace_zero(self):
        q = tile(5, 3)
        q[3:-3, 3:-3] = candidates(q)["biharmonic"]
        for axis in range(3):
            v = laplace(laplace(q[..., axis]))
            np.testing.assert_allclose(v[3:-3, 3:-3], 0, atol=1.0e-8)

    def test_energy_operator(self):
        for h, w in [(1, 1), (5, 3), (3, 5), (5, 5)]:
            mask, _, G, bend = basis(h, w)
            z = np.random.default_rng(11).normal(size=(h * w, 3))
            p = np.zeros(mask.shape + (3,))
            p[mask] = z
            B = sum(np.sum(np.diff(p, n=2, axis=ax) ** 2) for ax in (0, 1))
            B += 2 * np.sum(np.diff(np.diff(p, axis=1), axis=0) ** 2)
            E = sum(np.sum(np.diff(p, axis=ax) ** 2) for ax in (0, 1))
            self.assertAlmostEqual(B, (z * (bend @ z)).sum(), places=9)
            self.assertAlmostEqual(E, ((G @ z) ** 2).sum(), places=9)

    def test_screen(self):
        q = tile(3, 3, False)
        m = candidates(q)
        m["row_arc"] += np.array([0, 6, 0])
        self.assertIn("Horizontal and vertical arc proposals disagree", screen(q, m, 20))
        line = tile(3, 3, False)
        line[..., 0] += line[..., 1]
        line[..., 1] = 500
        self.assertIn("Small cell area", screen(line, candidates(line), 20))

    def test_normal_projection(self):
        q = tile(3, 3)
        src = q.copy()
        src[3:-3, 3:-3] = np.nan
        approx = fit(src)
        m = {k: (a, e, d, f) for k, a, e, d, f in inspect(q, 20)}
        accept, err, dist, flipped = m["sheet"]
        self.assertTrue(accept)
        self.assertEqual(flipped.sum(), 0)
        self.assertLessEqual(np.max(err - dist), 1.0e-10)
        for r, c in np.ndindex(err.shape):
            y, x = r + 3, c + 3
            n = np.cross(q[y + 1, x] - q[y - 1, x], q[y, x + 1] - q[y, x - 1])
            d = approx[r, c] - q[y, x]
            self.assertAlmostEqual(abs(n @ d) / norm(n), err[r, c], places=10)
            self.assertAlmostEqual(norm(d), dist[r, c], places=10)

    def test_invalid(self):
        for q in [
            tile(6, 3),
            tile(3, 0),
            np.zeros((9, 9, 3)),
            np.full((9, 9, 3), np.nan),
            np.zeros((3, 3)),
        ]:
            with self.assertRaises(ValueError):
                fit(q)


if __name__ == "__main__":
    unittest.main()
