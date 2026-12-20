"""Offline tests of the irregular reconstruction and scoring baselines."""

import unittest

import numpy as np

from crossing import controls
from enclosure import candidates, screen
from footprints import estimate, footprint
from test_enclosure import tile


class FootprintTest(unittest.TestCase):
    def test_square_matches_frozen(self):
        for n in (1, 2, 3, 4, 5):
            q = tile(n, n)
            ref = candidates(q)
            options, notes = estimate(q, np.ones((n, n), bool))
            for method in options:
                np.testing.assert_allclose(options[method], ref[method], rtol=0, atol=1.0e-7)
            self.assertEqual(notes, screen(q, ref, 20.0))

    def test_interventions(self):
        m = np.array([[0, 1, 1], [1, 1, 0], [0, 1, 0]], bool)
        q = tile(*m.shape)
        q[3:-3, 3:-3][~m, 2] += 1.2
        saved = q.copy()
        ref, notes = estimate(q, m)
        np.testing.assert_array_equal(q, saved)
        for v in [-1, 0, 1.0e8, np.nan, np.inf]:
            changed = q.copy()
            changed[3:-3, 3:-3][m] = v
            p, n = estimate(changed, m)
            self.assertEqual(n, notes)
            for k, xyz in p.items():
                np.testing.assert_array_equal(xyz, ref[k])
                np.testing.assert_array_equal(xyz[~m], q[3:-3, 3:-3][~m])

    def test_both_directions(self):
        m = np.array([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1], [0, 0, 1, 1, 0]], bool)
        q = tile(*m.shape)
        ref, _ = estimate(q, m)
        for i, j in zip(*np.nonzero(m)):
            vals = []
            weights = []
            for line, row, k, axis in [
                (q, m, i, "row_arc"),
                (q.transpose(1, 0, 2), m.T, j, "col_arc"),
            ]:
                first = np.flatnonzero(row[k])[0] + 3
                length = int(row[k].sum())
                left = line[k + 3 : k + 4, first - 3 : first]
                right = line[k + 3 : k + 4, first + length : first + length + 3]
                col = j if axis == "row_arc" else i
                curve = controls(left, right, length)["arc"][0, col + 3 - first]
                np.testing.assert_allclose(curve, ref[axis][i, j], atol=1e-9, rtol=0)
                vals.append(curve)
                weights.append(1.0 / length**2)
            np.testing.assert_allclose(
                np.average(vals, axis=0, weights=weights), ref["arc"][i, j], atol=1e-9, rtol=0
            )

    def test_affine_and_transpose(self):
        for m in [
            np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1]], bool),
            np.array([[1, 1, 1], [0, 1, 0]], bool),
            np.ones((5, 1), bool),
        ]:
            if m.shape == (3, 3):
                with self.assertRaises(ValueError):
                    footprint(m)
                continue
            for curved in (False, True):
                q = tile(*m.shape, curved)
                p, _ = estimate(q, m)
                for i in range(4):
                    r, _ = estimate(np.rot90(q, i), np.rot90(m, i))
                    for k in ("sheet", "smooth", "arc"):
                        np.testing.assert_allclose(r[k], np.rot90(p[k], i), rtol=0, atol=5.0e-7)
                        if not curved:
                            np.testing.assert_allclose(p[k], q[3:-3, 3:-3], rtol=0, atol=1.0e-8)

    def test_invalid(self):
        for m in [
            np.ones((6, 1), bool),
            np.eye(2, dtype=bool),
            np.array([1]),
            np.ones((3, 3)),
            np.zeros((2, 2), bool),
        ]:
            with self.assertRaises(ValueError):
                footprint(m)
        m = np.array([[1, 0], [1, 1]], bool)
        for y, x in ((0, 0), (3, 4), (5, 2)):
            q = tile(2, 2)
            q[y, x] = -1
            with self.assertRaises(ValueError):
                estimate(q, m)


if __name__ == "__main__":
    unittest.main()
