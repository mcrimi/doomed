import csv
import json
import unittest
from importlib.util import find_spec
from itertools import permutations

import numpy as np

import external_eval as e


class ExternalTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("sklearn"), "optional fitting dependencies")
    def test_unsigned_labels(self):
        from external_fit import fit_ridge

        x = np.eye(10)
        y = np.arange(10, dtype=np.uint8)
        np.testing.assert_array_equal(fit_ridge(x, y).predict(x), y)

    def test_correction_scope(self):
        with np.load(e.OUT / "invalid/digits.npz", allow_pickle=False) as orig:
            np.testing.assert_array_equal(
                orig["correct"][:, :, 1:], e.read("digits")[0][:, :, 1:]
            )

        def unaffected(file):
            with file.open() as f:
                return [row for row in csv.DictReader(f) if row["first"] != "ridge"]

        self.assertEqual(
            unaffected(e.OUT / "invalid/risks.csv"), unaffected(e.OUT / "risks.csv")
        )

    def test_assignment_constraints(self):
        self.assertEqual(len(set(map(tuple, e.U))), 455)
        self.assertEqual(len(set(map(tuple, e.S))), 125)
        for panels in (e.U, e.S):
            self.assertTrue(np.all(np.diff(np.sort(panels), axis=1) > 0))
            np.testing.assert_array_equal(np.bincount(panels.ravel()), len(panels) // 5)
        self.assertTrue(np.all(e.S % 3 == np.arange(3)))
        for n, _, _ in e.TASKS.values():
            for batch in e.S[e.indices("R", np.random.default_rng(42), 3, n)]:
                np.testing.assert_array_equal(np.bincount(batch.ravel()), n // 5)

    def test_variance_by_enumeration(self):
        grid = np.random.default_rng(42).integers(-1, 2, size=(5, 15, 3))
        actual = e.exact(grid)
        for fixed, independent, panels in [("U", "I", e.U), ("S", "J", e.S)]:
            per_row = grid[:, panels].sum(axis=2)
            np.testing.assert_allclose(actual[fixed], per_row.sum(0).std(0) * 100 / 15)
            np.testing.assert_allclose(
                actual[independent], np.sqrt(per_row.var(1).sum(0)) * 100 / 15
            )
        # Five rows permit enumerating all 120 assignments within each stratum.
        v = np.zeros(3)
        for g in range(3):
            choices = np.array(list(permutations(range(g, 15, 3))))
            v += grid[np.arange(5), choices].sum(1).var(0)
        np.testing.assert_allclose(actual["R"], np.sqrt(v) * 100 / 15)

    def test_inclusive_tie(self):
        np.testing.assert_array_equal(
            e.classify(2 * np.arange(-2, 3), 200), [-1, 0, 0, 0, 1]
        )

    def test_archive_and_decision(self):
        summary = json.loads((e.OUT / "summary.json").read_text())
        with (e.OUT / "risks.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 30)
        for task in e.TASKS:
            flags, models, _ = e.read(task)
            result = summary[task]
            for key in "UISJR":
                cases = [r for r in rows if r["task"] == task and r["design"] == key]
                for (i, j), r in zip(e.C, cases, strict=True):
                    self.assertEqual([r["first"], r["second"]], [models[i], models[j]])
                    self.assertAlmostEqual(
                        float(r["gap_pp"]),
                        100 * (flags[:, :, j].mean() - flags[:, :, i].mean()),
                    )
                    self.assertAlmostEqual(
                        float(r["error"]),
                        sum(
                            float(r[k]) for k in ["missed", "reversed", "false_winner"]
                        ),
                    )
                    np.testing.assert_allclose(
                        float(r["audit_rmse_pp"]), float(r["rmse_pp"]), rtol=0.03
                    )
                for field, value in result["means"][key].items():
                    self.assertAlmostEqual(
                        value, np.mean([float(r[field]) for r in cases])
                    )
            m = result["means"]
            reduction = 1 - m["I"]["rmse_pp"] / m["U"]["rmse_pp"]
            upper = m["I"]["error"] - m["U"]["error"] + np.sqrt(np.log(800) / 40000)
            self.assertAlmostEqual(upper, result["comparisons"]["I-U"]["upper99"])
            self.assertEqual(
                result["qualifies"],
                task == "digits" and reduction >= 0.25 and upper <= 0.02,
            )
        self.assertFalse(summary["replication"])
