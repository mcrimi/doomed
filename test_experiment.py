"""Regression tests against the published measurements, plus model invariants."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from analyze import read
from metrics import paired_mean
from models import INPUT, Predictor
from report import render
from score import retrieval

ROOT = Path(__file__).resolve().parent


class Experiment(unittest.TestCase):
    def test_file_matches_readers(self):
        data = json.loads((ROOT / "results.json").read_text())
        self.assertEqual(
            render(data, read(ROOT / "branches.csv")[122]),
            (ROOT / "doomed.html").read_text(),
        )
        for policy in data["policies"].values():
            rows = policy["cases"]
            self.assertEqual([r["seed"] for r in rows], list(range(1536, 1792)))
            for key, metric in policy["metrics"].items():
                values = []
                for r in rows:
                    l, rgt = r["scores"][key]
                    a, b = r["y"]
                    values.append(a if l > rgt else b if rgt > l else (a + b) / 2)
                self.assertAlmostEqual(np.mean(values), metric["survival"])
                self.assertEqual(
                    sum(r["complete"] for r in rows),
                    metric.get("n_complete", sum(r["complete"] for r in rows)),
                )

    def test_retrieval(self):
        arr = np.array([[[1.0], [4.0]], [[0.0], [1.0]]])
        self.assertEqual(retrieval(arr, arr), 1)
        self.assertEqual(retrieval(arr, arr[::-1]), 0)
        self.assertEqual(retrieval(arr * 0, arr), 0.5)

    def test_blind_must_tie(self):
        x = torch.randn(9, 3, INPUT)
        net = Predictor("blind")
        prediction, _ = net(x)
        torch.testing.assert_close(prediction[:, 0], prediction[:, 1], rtol=0, atol=0)

    def test_swap_action_order(self):
        x = torch.randn(9, 3, INPUT)
        net = Predictor("jepa")
        pred, _ = net(x)
        net.actions = net.actions.flip(0)
        after, _ = net(x)
        torch.testing.assert_close(pred, after.flip(1))

    def test_override_replay(self):
        with (ROOT / "override.csv").open() as f:
            rows = list(csv.DictReader(f))
        for moving in ["False", "True"]:
            group = [r for r in rows if r["moving"] == moving]
            self.assertEqual([int(r["seed"]) for r in group], list(range(1792, 2048)))
            for r in group:
                choices = {float(r["left"]), float(r["right"])}
                if not r["tic"]:
                    self.assertEqual(choices, {float(r["base"])})
                else:
                    self.assertTrue(4 <= int(r["tic"]) < 175)
                for model in ["ridge", "direct", "pixel", "jepa", "paired"]:
                    self.assertIn(float(r[model]), choices)
                self.assertEqual(float(r["blind"]), np.mean(list(choices)))
        self.assertEqual(paired_mean([0, 1], [0, 0]), (0, [0, 0]))


if __name__ == "__main__":
    unittest.main()
