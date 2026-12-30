"""Regression checks for the seed-clustered evaluator. Run python -m unittest."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from metrics import evaluate


class DecisionTests(unittest.TestCase):
    def test_row_weighting_ties_and_ceiling(self):
        y = [[1, 0], [0, 1], [1, 1], [0, 0], [0, 1]]
        scores = [[2, 0], [1, 0], [8, 9], [3, 2], [1, 1]]
        r = evaluate([0, 1, 1, 2, 2], y, scores)
        self.assertEqual((r["n"], r["n_seeds"]), (5, 3))
        self.assertEqual((r["n_decisive"], r["n_decisive_ties"]), (3, 1))
        self.assertEqual(r["ceiling"], 4 / 5)
        self.assertEqual(r["random_survival"], 0.5)
        self.assertEqual(r["decisive_accuracy"], 0.5)
        self.assertEqual(r["survival"], 2.5 / 5)
        json.dumps(r, allow_nan=False)

    def test_pairs_are_resampled_together(self):
        y = np.array([[1, 0], [0, 1], [0, 1], [0, 0]])
        r = evaluate(np.arange(4), y, y, 1 - y)
        self.assertEqual(r["delta_survival"], 0.75)
        self.assertEqual(r["delta_decisive_accuracy_ci95"], [1, 1])
        tied = evaluate(np.arange(4), y, y, y)
        self.assertEqual(tied["delta_survival_ci95"], [0, 0])
        self.assertEqual(tied["delta_decisive_accuracy_ci95"], [0, 0])

    def test_cluster_replication_does_not_shrink_intervals(self):
        seed = np.arange(20)
        y = np.tile([[1, 0], [0, 1]], (10, 1))
        scores = np.tile([1, 0], (20, 1))
        args = (seed, y, scores, 1 - scores)
        one = evaluate(*args)
        many = evaluate(*(np.repeat(x, 35, axis=0)[::-1] for x in args))
        for metric in ("survival_ci95", "delta_decisive_accuracy_ci95"):
            self.assertEqual(one[metric], many[metric])
            self.assertLess(one[metric][0], one[metric][1])

    def test_renaming_directions_preserves_scores(self):
        seeds = [1, 1, 1, 2]
        y = np.array([[1, 0], [0, 1], [1, 1], [1, 0]])
        scores = np.array([[0, 0], [2, 1], [-1, 0], [3, 2]])
        r = evaluate(seeds, y, scores, y)
        flipped = evaluate(seeds, y[:, ::-1], scores[:, ::-1], y[:, ::-1])
        self.assertEqual(r, flipped)
        self.assertEqual(r["delta_decisive_accuracy"], -0.5)
        self.assertEqual(r["delta_survival"], -1.5 / 4)
        # The two seed-level accuracies are .25 and 1. A random fork gives .5.
        self.assertEqual(r["decisive_accuracy"], 0.5)

    def test_undefined_metrics_are_null(self):
        y = [[0, 0], [1, 1]]
        r = evaluate(["a", "b"], y, y, y)
        for field in ("decisive_accuracy", "delta_decisive_accuracy"):
            self.assertIsNone(r[field])
            self.assertIsNone(r[field + "_ci95"])
        json.dumps(r, allow_nan=False)
        y = [[1, 0], [0, 1], [0, 0]]
        r = evaluate([1, 1, 2], y, y)
        self.assertEqual(r["decisive_accuracy"], 1)
        self.assertIsNone(r["decisive_accuracy_ci95"])
        self.assertEqual(r["n_decisive_seeds"], 1)

    def test_bad_data(self):
        y = [[1, 0]]
        for args in [
            ([], [], []),
            ([1, 2], y, y),
            ([np.nan], y, y),
            ([1], [[0, 2]], y),
            ([1], y, [0.5]),
            ([1], y, [[np.inf, 2]]),
            ([1], y, y, [[1, np.nan]]),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                evaluate(*args)

    def test_pilot_agrees_with_published_counts(self):
        with Path(__file__).with_name("transfer.csv").open() as f:
            rows = list(csv.DictReader(f))
        for policy, hits, possible in [("idle", 164, 170), ("moving", 148, 185)]:
            group = [r for r in rows if r["policy"] == policy]
            result = evaluate(
                [r["seed"] for r in group],
                [[int(r["L"]), int(r["R"])] for r in group],
                [[r["choice"] == "L", r["choice"] == "R"] for r in group],
            )
            self.assertEqual(result["survival"], hits / 256)
            self.assertEqual(result["ceiling"], possible / 256)
            self.assertEqual(result["decisive_accuracy"], hits / possible)


if __name__ == "__main__":
    unittest.main()
