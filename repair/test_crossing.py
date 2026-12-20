"""Invariance, masked-node isolation and boundary guards for the crossing proposal."""

import unittest

import numpy as np

from crossing import consistent, controls, fill, propose


class Crossing(unittest.TestCase):
    def setUp(self):
        self.ct = np.zeros((82, 120, 153), np.uint8)
        self.ct[39:42] = 95
        x, y = np.meshgrid(np.arange(15, 146, 10), np.arange(20, 101, 10))
        self.q = np.stack((x, y, np.full_like(x, 40)), axis=2).astype(float)

    def test_all_widths(self):
        for w in range(1, 9):
            tile = self.q[:, : w + 6]
            ans = propose(self.ct, tile[:, :3], tile[:, -3:], w)
            for pred in (ans.surface, *ans.controls.values()):
                np.testing.assert_allclose(pred, tile[:, 3:-3], atol=2e-7)
            self.assertTrue(np.isfinite(ans.risk).all())
            self.assertTrue(consistent(tile[:, :3], tile[:, -3:], w, 10).all())
            np.testing.assert_allclose(ans.supported, 1.0, atol=1e-7)

    def test_ct_and_anchor_isolation(self):
        tile = self.q.copy()
        tile[:, :, 2] += 3 * np.sin(tile[:, :, 0] / 23) + 0.4 * np.sin(tile[:, :, 1] / 10)
        before = tile.copy()
        a = propose(self.ct, tile[:, :3], tile[:, -3:], 8)
        np.testing.assert_array_equal(tile, before)
        tile[:, 3:-3] = np.nan
        b = propose(self.ct, tile[:, :3].copy(), tile[:, -3:].copy(), 8)
        np.testing.assert_array_equal(a.surface, b.surface)
        c = propose(0 * self.ct, tile[:, :3], tile[:, -3:], 8)
        np.testing.assert_array_equal(a.controls["spacing"], c.controls["spacing"])
        np.testing.assert_allclose(c.surface, c.controls["spacing"], atol=1.0e-8)
        self.assertTrue((c.supported == 0).all())

    def test_both_directions(self):
        p = self.q.copy()
        p[:, :, 2] += 4 * np.sin(p[:, :, 0] / 22) + np.cos(p[:, :, 1] / 52)
        rng = np.random.default_rng(669)
        ct = rng.integers(0, 210, self.ct.shape, dtype=np.uint8)
        a = propose(ct, p[:, :3], p[:, -3:], 8)
        for index in (np.s_[:, ::-1], np.s_[::-1, :]):
            rev = p[index]
            b = propose(ct, rev[:, :3], rev[:, -3:], 8)
            np.testing.assert_allclose(a.surface, b.surface[index], atol=1.0e-7)
            np.testing.assert_allclose(a.risk, b.risk[index], atol=1.0e-7)
            for name, grid in a.controls.items():
                np.testing.assert_allclose(grid, b.controls[name][index], atol=1.0e-7)

    def test_circular_tangent_rule(self):
        t = np.linspace(-0.6, 0.6, 14)
        x, y = np.meshgrid(t, np.arange(5))
        p = np.stack((80 * np.sin(x), 15 * y, 80 * np.cos(x)), axis=-1)
        left, right = p[:, :3].copy(), p[:, -3:].copy()
        curve = controls(left, right, 8)["arc"]
        for row in range(5):
            a, b, c, d, e, f = np.concatenate((left[row], right[row]))
            tangents = [(3 * c - 4 * b + a) / 2, (-3 * d + 4 * e - f) / 2]
            m, n = [v / np.linalg.norm(v) for v in tangents]
            angle = np.arccos(m @ n)
            length = np.linalg.norm(d - c) * angle / (2 * np.sin(angle / 2))
            # Independent Bernstein form with matching endpoint derivatives.
            control = np.array([c, c + length * m / 3, d - length * n / 3, d])
            for k in range(1, 9):
                u = k / 9
                coefficients = np.array(
                    [(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u**3]
                )
                np.testing.assert_allclose(curve[row, k - 1], coefficients @ control, atol=1.0e-10)

    def test_reject_invalid(self):
        p = self.q
        a, b = p[:, :3], p[:, -3:]
        self.assertFalse(consistent(a, b, 8, 20.0).any())
        for w in (False, 0, 9, 3.5):
            with self.assertRaises(ValueError):
                propose(self.ct, a, b, w)
        with self.assertRaises(ValueError):
            propose(self.ct[:20], a, b, 8)
        with self.assertRaises(ValueError):
            fill(a * 0, b, 8)
        with self.assertRaises(ValueError):
            propose(self.ct, a * np.nan, b, 8)


if __name__ == "__main__":
    unittest.main()
