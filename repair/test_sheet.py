"""Synthetic checks independent of any scroll or CT volume."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sheet import _length_prior, _operators, fill


def cylinder(rows=11, width=5, angle=0.2):
    i, j = np.indices((rows, width + 6))
    theta = (j - (width + 5) / 2) * angle
    return np.stack((100 * np.sin(theta), 20 * i, 100 * np.cos(theta)), axis=-1)


class SheetTest(unittest.TestCase):
    def test_affine_charts(self):
        for rows, width in [(3, 1), (6, 2), (11, 3), (11, 4), (11, 5)]:
            i, j = np.indices((rows, width + 6))
            data = np.stack([2 * i + 17 * j, 4 * i - j, 9 + i + j], axis=-1)
            result = fill(data[:, :3], data[:, -3:], width)
            assert_allclose(result, data[:, 3:-3], atol=1e-8, rtol=0)

    def test_polyharmonic_reproduces_quadratic(self):
        i, j = np.indices((11, 11))
        data = np.stack([i * j + j, i**2 - j, i + j**2], axis=-1)
        result = fill(data[:, :3], data[:, -3:], 5, refine=False)
        assert_allclose(result, data[:, 3:-3], atol=1e-8, rtol=0)

    def test_constant_step_cylinder(self):
        for width in (2, 3, 4, 5):
            data = cylinder(width=width)
            left, right = data[:, :3], data[:, -3:]
            result = fill(left, right, width)
            err = np.linalg.norm(result - data[:, 3:-3], axis=-1)
            self.assertLess(np.max(err), 0.5)
            full = np.concatenate((left, result, right), axis=1)
            d = np.linalg.norm(np.diff(full, axis=1), axis=-1)
            self.assertLess(np.max(np.abs(d - 200 * np.sin(0.1))), 0.01)

    def test_no_mutation_and_reversibility(self):
        data = cylinder() + np.random.default_rng(17).normal(0, 0.2, (11, 11, 3))
        original = data.copy()
        left, right = data[:, :3], data[:, -3:]
        left.flags.writeable = False
        right.flags.writeable = False
        expected = fill(left, right, 5)
        assert_array_equal(data, original)
        rev = fill(right[:, ::-1], left[:, ::-1], 5)
        assert_allclose(rev[:, ::-1], expected, atol=1e-7, rtol=0)
        rev = fill(left[::-1], right[::-1], 5)
        assert_allclose(rev[::-1], expected, atol=1e-7, rtol=0)
        q, _ = np.linalg.qr(np.random.default_rng(29).normal(size=(3, 3)))

        def moved(x):
            return 3.7 * np.einsum("ij,...j->...i", q, x) + [1e4, -5e3, 1e3]

        assert_allclose(fill(moved(left), moved(right), 5), moved(expected), atol=1e-7, rtol=0)

    def test_dual_linearization_matches_full_problem(self):
        # Independent least-squares check for a single update in one row.
        rng = np.random.default_rng(14)
        for width in (2, 3, 4, 5):
            _, G, B, C, D = _operators(11, width)
            q = rng.normal(size=(width + 1, 3))
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            rhs = rng.normal(size=width + 1)
            inverse = 0.02
            gram = D * np.einsum("ik,jk->ij", q, q) + inverse * np.eye(width + 1)
            dual = np.linalg.solve(gram, rhs)
            actual = np.einsum("ij,jk->ik", C, dual[:, None] * q)
            J = (G[:, :, None] * q[:, None, :]).reshape(width + 1, -1)
            bending = np.sqrt(inverse) * np.kron(B, np.eye(3))
            lhs = np.vstack([J, bending])
            target = np.r_[rhs, np.zeros(len(bending))]
            expected = np.linalg.lstsq(lhs, target, rcond=None)[0]
            assert_allclose(actual.ravel(), expected, atol=1e-10, rtol=0)

    def test_energy_does_not_increase(self):
        rng = np.random.default_rng(29)
        for w in (2, 3, 4, 5):
            data = cylinder(width=w) + rng.normal(0, 0.5, (11, w + 6, 3))
            l, r = data[:, :3], data[:, -3:]
            initial = fill(l, r, w, refine=False)
            result = fill(l, r, w)
            target, inverse = _length_prior(l, r, w)

            def cost(x, l=l, r=r, target=target, initial=initial, inverse=inverse):
                e = np.diff(np.concatenate([l[:, -1:], x, r[:, :1]], axis=1), axis=1)
                residual = np.linalg.norm(e, axis=-1) - target
                shift = np.pad(x - initial, ((0, 0), (2, 2), (0, 0)))
                bend = np.diff(shift, axis=1, n=2)
                return np.sum(residual**2, axis=1) + inverse * np.sum(bend**2, axis=(1, 2))

            self.assertTrue(np.all(cost(result) <= cost(initial) + 1e-10))

    def test_reject_invalid_banks_and_width(self):
        data = cylinder()
        left, right = data[:, :3], data[:, -3:]
        for l, r, w in [
            (left, right, 0),
            (left, right, 1.2),
            (left, right, True),
            (left, right[:-1], 5),
            (left[:2], right[:2], 5),
            (left, right * np.nan, 5),
            (left * 0, right, 5),
        ]:
            with self.assertRaises(ValueError):
                fill(l, r, w)


if __name__ == "__main__":
    unittest.main()
