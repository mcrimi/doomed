"""Checks for controller immutability, seeded matching and transfer measurements."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from frozen import load, scores
from rooms import check_rooms
from shift_stats import MODELS, analyze, read_group


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with Path("transfer/trials.csv").open() as f:
            cls.records = list(csv.DictReader(f))

    def test_engine_factors(self):
        check_rooms()

    def test_no_training_state_required(self):
        values = load()
        out = scores(values, torch.zeros((2, 3, 3600)))
        self.assertEqual(set(out), set(MODELS))
        for a in out.values():
            self.assertEqual(a.shape, (2, 2))
            self.assertTrue(np.isfinite(a).all())
        np.testing.assert_equal(out["blind"][:, 0], out["blind"][:, 1])

    def test_tables_reproduce(self):
        report = analyze()
        self.assertEqual(report, json.loads(Path("transfer/summary.json").read_text()))
        fast = report["alarm"]["moving"]["fast"]
        self.assertEqual(fast["decisive"], 94)
        for key in ["ridge", "jepa"]:
            self.assertEqual(fast["models"][key]["accuracy"], 0.5)
        for task in report.values():
            for cells in task.values():
                for name, cell in cells.items():
                    m = cell["models"]
                    for key in MODELS:
                        a = m[key]
                        self.assertEqual(
                            a["survivors"],
                            m["base"]["survivors"] + a["rescues"] - a["harms"],
                        )
                        self.assertLessEqual(a["survivors"], m["best"]["survivors"])
                        if name == "both":
                            counts = [
                                cells[c]["models"][key]["survivors"]
                                for c in ["original", "taper", "fast", "both"]
                            ]
                            self.assertAlmostEqual(
                                a["interaction"]["delta"],
                                np.dot(counts, [1, -1, -1, 1]) / 256,
                            )

    def test_timing_and_seeds(self):
        paired = {}
        for r in self.records:
            key = (r["condition"], r["policy"], r["seed"])
            death = int(r["death"])
            self.assertEqual(paired.setdefault(key, death), death)
            if r["task"] == "warning":
                self.assertEqual(int(r["tic"]), death - 7)
            else:
                self.assertEqual(int(r["base"]), int(death > 175))
                if r["tic"]:
                    self.assertTrue(4 <= int(r["tic"]) < min(175, death))
                else:
                    self.assertEqual(r["left"], r["base"])
                    self.assertEqual(r["right"], r["base"])
            self.assertEqual(r["blind"], "=" if r["tic"] else "")
        self.assertEqual(len(paired), 2048)
        with self.assertRaises(ValueError):
            read_group([self.records[0]] * 256)


if __name__ == "__main__":
    unittest.main()
