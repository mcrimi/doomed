"""Independent checks for the finite-archive pilot."""

import csv
import json
import unittest
from itertools import product

import numpy as np

from sampling import ROOT, analyze, assignments, classify, load_grid, variance


class Sampling(unittest.TestCase):
    def test_boundary_inclusive(self):
        np.testing.assert_equal(
            classify(np.array([-33, -32, 0, 32, 33]), 3200), [-1, 0, 0, 0, 1]
        )

    def test_exact_correlated_variance(self):
        # Enumerate all draws and balanced assignments on small nontrivial grids.
        for n in [3, 4, 5, 6]:
            x = np.random.default_rng(n).integers(-2, 3, (n, 1, 3, 2))
            outcomes = list(product(range(3), repeat=n))
            balanced = [o for o in outcomes if np.ptp(np.bincount(o, minlength=3)) <= 1]
            for design, draws in [("I", outcomes), ("R", balanced)]:
                scores = x[np.arange(n), 0, np.array(draws)].sum(1)
                np.testing.assert_allclose(
                    variance(x)[design], scores.var(0), atol=1e-12
                )

    def test_permutation(self):
        rng = np.random.default_rng(1)
        for groups in assignments(rng, "R", 10, 800, 4, 9):
            for group in groups:
                self.assertEqual(sorted(np.bincount(group).tolist()), [88] + [89] * 8)

    def test_reference_agrees_with_09(self):
        names, x = load_grid()
        for (task, scope, kind), gap in zip(names, x.mean((0, 1, 2)) / 2, strict=True):
            with (ROOT / f"{task}_grid_metrics.csv").open() as f:
                score = {
                    r["model"]: float(r["survival"])
                    for r in csv.DictReader(f)
                    if r["init"] == "ensemble" and r["subset"] == "all"
                }
            self.assertAlmostEqual(
                score[f"{scope}_{kind}"] - score[f"{scope}_direct"], gap
            )

    def test_published_results(self):
        rows, summary = analyze()
        published = json.loads((ROOT / "sampling.json").read_text())
        self.assertEqual(summary["adopt_rotation"], published["adopt_rotation"])
        self.assertFalse(summary["adopt_rotation"])
        with (ROOT / "sampling.csv").open() as f:
            for record, stored in zip(rows, csv.DictReader(f), strict=True):
                self.assertAlmostEqual(
                    record["error"],
                    sum(record[k] for k in ("reversed", "false_winner", "missed")),
                )
                for k, v in record.items():
                    if isinstance(v, str):
                        self.assertEqual(v, stored[k])
                    else:
                        self.assertAlmostEqual(v, float(stored[k]), places=10)
                self.assertLess(
                    abs(record["observed_rmse_pp"] / record["rmse_pp"] - 1), 0.03
                )
