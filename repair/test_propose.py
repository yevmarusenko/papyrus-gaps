"""Synthesize a chart without any external scan or network access."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch as replace

import numpy as np
import tifffile

import propose
from enclosure import candidates


class ReviewTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.path = self.base / "input"
        self.path.mkdir()
        (self.path / "zarray.json").write_text(json.dumps({"shape": [110, 540, 540]}))
        self.dest = self.base / "review"
        y, x = np.indices((19, 23), dtype=np.float32)
        self.clean = np.stack([x * 20, y * 20, x * 0.2 + y * 0.07 + 50], axis=-1).astype(np.float32)
        self.base_meta = {
            "uuid": "one",
            "type": "seg",
            "format": "tifxyz",
            "area_vx2": 144000,
            "scale": [0.05, 0.05],
            "bbox": [self.clean.min((0, 1)).tolist(), self.clean.max((0, 1)).tolist()],
        }

    def write(self, values=None, meta=None):
        q = self.clean.copy()
        if values is None:
            q[7:10, 8:11] = -1
        else:
            q = values
        for j, n in enumerate("xyz"):
            tifffile.imwrite(self.path / f"{n}.tif", q[..., j], metadata=None)
        (self.path / "meta.json").write_text(json.dumps(self.base_meta if meta is None else meta))
        return q

    def test_round_trip(self):
        for i, (mode, h, w) in enumerate(
            [
                ("hole", 3, 3),
                ("hole", 5, 5),
                ("rows", 2, 11),
                ("columns", 11, 5),
                ("rows", 5, 11),
                ("columns", 11, 2),
            ]
        ):
            with self.subTest(mode=mode, h=h, w=w):
                q = self.clean.copy()
                q[4 : 4 + h, 5 : 5 + w] = -1
                q[1, 1] = -1
                self.write(q)
                source = propose.read_chart(self.path)
                p = propose.analyze(source, 4, 5, min(h, w), mode)
                self.assertFalse(p.report["reasons"])
                folder = self.base / f"proposal{i}.tifxyz"
                propose.save(source, p, folder)
                self.assertEqual(source.hashes, propose.signatures(self.path))
                j = json.loads((folder / "meta.json").read_text())
                self.assertNotIn("area_vx2", j)
                self.assertEqual(j["uuid"], folder.name)
                self.assertEqual(j["bbox"], self.base_meta["bbox"])
                ledger = json.loads((folder / "review.json").read_text())
                self.assertEqual(source.hashes, ledger["input_sha256"])
                for n in "xyz":
                    self.assertEqual(
                        ledger["output_sha256"][n + ".tif"], propose.digest(folder / f"{n}.tif")
                    )
                out = np.stack([tifffile.imread(folder / f"{n}.tif") for n in "xyz"], axis=-1)
                valid = np.ones(q.shape[:2], bool)
                valid[4 : 4 + h, 5 : 5 + w] = False
                np.testing.assert_array_equal(out[valid].view(np.uint32), q[valid].view(np.uint32))
                np.testing.assert_allclose(out[~valid], self.clean[~valid], atol=1e-3, rtol=0)
                with self.assertRaises(ValueError):
                    propose.read_chart(folder)

    def test_irregular_preservation(self):
        q = self.clean.copy()
        mask = np.array([[0, 1, 1], [1, 1, 0], [1, 0, 0], [1, 0, 0]], bool)
        q[6:10, 7:10][mask] = -1
        q[6, 7, 2] += 0.27
        self.write(q)
        chart = propose.read_chart(self.path)
        offer = propose.find_shape(chart, 6, 7)
        self.assertEqual(offer.report["missing_sites"], 6)
        self.assertEqual(offer.report["status"], "inspect")
        propose.save(chart, offer, self.dest)
        other = np.stack([tifffile.imread(self.dest / f"{c}.tif") for c in "xyz"], axis=-1)
        self.assertTrue((other >= 0).all())
        np.testing.assert_array_equal(other[q >= 0].view(np.uint32), q[q >= 0].view(np.uint32))

    def test_extent(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "native volume"):
            propose.read_chart(self.path, (15, 500, 450))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            propose.read_chart(self.path, (999, 999))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            propose.read_chart(self.path, (999, -1, 33))

    def test_dont_overwrite(self):
        self.write()
        src = propose.read_chart(self.path)
        p = propose.analyze(src, 7, 8, 3)
        self.dest.mkdir()
        with self.assertRaises(FileExistsError):
            propose.save(src, p, self.dest)
        with self.assertRaises(ValueError):
            propose.save(src, p, self.path / "nested")
        self.assertEqual(list(self.dest.iterdir()), [])
        self.assertEqual(src.hashes, propose.signatures(self.path))

    def test_empty_or_partly_measured_hole(self):
        src = self.write()
        q = propose.read_chart(self.path)
        for y, x, n in [
            (6, 8, 3),
            (7, 8, 5),
            (2, 1, 3),
            (13, 3, 3),
            (8, 6, 1),
            (6, 9, 4),
            (8, 9, 8),
        ]:
            with self.assertRaises(ValueError):
                propose.analyze(q, y, x, n)
        src[8, 9] = self.clean[8, 9]
        self.write(src)
        with self.assertRaises(ValueError):
            propose.analyze(propose.read_chart(self.path), 7, 8, 3)

    def test_missing_border_is_unsafe(self):
        src = self.write()
        src[4, 5] = -1
        self.write(src)
        chart = propose.read_chart(self.path)
        reports = list(propose.survey(chart))
        # Both the single missing site and the 3 × 3 opening now qualify
        # as footprints. Each one's frame includes a gap from the other.
        self.assertEqual([(r["row"], r["column"]) for r in reports], [(4, 5), (7, 8)])
        self.assertTrue(all(r["status"] == "hold" for r in reports))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            propose.analyze(chart, 7, 8, 3)

    def test_corrupt_measurement(self):
        for wrong in (np.inf, np.nan, -1, -30):
            src = self.write()
            src[6, 5, 2] = wrong
            self.write(src)
            with self.assertRaises(ValueError):
                propose.read_chart(self.path)
        self.write(self.clean.astype(np.float64))
        with self.assertRaises(ValueError):
            propose.read_chart(self.path)

    def test_bad_meta(self):
        for change in [
            {"scale": [1, 0.05]},
            {"bbox": [[1, 1, 1], [10, 10, 10]]},
            {"type": "vol"},
            {"format": "mesh"},
        ]:
            self.write(meta={**self.base_meta, **change})
            with self.assertRaises(ValueError):
                propose.read_chart(self.path)
        self.write()
        (self.path / "mask.tif").touch()
        with self.assertRaisesRegex(ValueError, "masks"):
            propose.read_chart(self.path)

    def test_modified_inputs(self):
        self.write()
        g = propose.read_chart(self.path)
        p = propose.analyze(g, 7, 8, 3)
        (self.path / "meta.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            propose.save(g, p, self.dest)
        self.assertFalse(self.dest.exists())

    def test_modified_proposal(self):
        self.write()
        g = propose.read_chart(self.path)
        p = propose.analyze(g, 7, 8, 3)
        p.proposal[0, 0, 1] += 1
        with self.assertRaisesRegex(ValueError, "changed"):
            propose.save(g, p, self.dest)
        self.assertFalse(self.dest.exists())

    def test_invalid_comparator(self):
        self.write()
        g = propose.read_chart(self.path)

        def injected(q):
            result = candidates(q)
            result["row_arc"][:] = np.nan
            return result

        with (
            replace.object(propose, "candidates", injected),
            self.assertRaisesRegex(ValueError, "row_arc"),
        ):
            propose.analyze(g, 7, 8, 3)

    def test_outlier_hold(self):
        q = self.write()
        q[7, 7, 2] += 24
        self.base_meta["bbox"][1][2] = float(q[..., 2].max())
        self.write(q)
        chart = propose.read_chart(self.path)
        p = propose.analyze(chart, 7, 8, 3)
        self.assertEqual(p.report["status"], "hold")
        with self.assertRaises(ValueError):
            propose.save(chart, p, self.dest)
        self.assertFalse(self.dest.exists())

    def test_strip_checks_extra_rows(self):
        q = self.clean.copy()
        q[4:15, 8:11] = -1
        q[3, 9, 2] += 24
        self.base_meta["bbox"][1][2] = float(q[..., 2].max())
        self.write(q)
        p = propose.analyze(propose.read_chart(self.path), 4, 8, 3, "columns")
        self.assertTrue(any("strip" in r for r in p.report["reasons"]))


if __name__ == "__main__":
    unittest.main()
