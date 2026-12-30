"""Checks of the Experiment 05 interventions and held-out comparisons."""

import json
import unittest

import numpy as np
import torch

from decision import components, contrast, cosine, read, representations
from decision_data import FIT, OUT, TEST
from decision_stats import summarize
from frozen import fingerprint, load, scores
from models import REPEATS
from report import decision_data


class Diagnosis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read("margins")

    def test_shared_scores_cancel_common_information(self):
        base = load()
        x = torch.randn(11, 3, 3600, generator=torch.Generator().manual_seed(0))
        with np.load(OUT / "targets.npz") as f:
            targets = dict(f)
        self.assertEqual(
            fingerprint(targets), json.loads((OUT / "targets.json").read_text())
        )
        gaps = []
        for seed in REPEATS:
            _, z, actual = representations(seed, base, targets, x, x[:, :2])
            self.assertEqual(actual.shape, z.shape)
            m, d = components(z)
            np.testing.assert_allclose(
                components(z.astype(float) + m[:, None, :])[1], d, atol=1e-9
            )
            np.testing.assert_allclose(components(z[:, ::-1])[1], -d)
            gaps.append(d @ base[f"jepa-{seed}/w"])
        left, right = scores(base, x)["jepa"].T
        np.testing.assert_allclose(np.mean(gaps, 0), left - right, atol=1e-5)

    def test_contrast_has_no_offset_or_test_leakage(self):
        rng = np.random.default_rng(2027)
        d = rng.normal(size=(24, 8))
        y = rng.normal(size=len(d))
        fit = np.arange(len(d)) < 20
        d[-3] = -d[-2]
        score = contrast(d, y, fit)
        self.assertAlmostEqual(score[-3], -score[-2])
        y[~fit] = np.nan
        d[-1] *= 1e6
        np.testing.assert_allclose(contrast(d, y, fit)[:-1], score[:-1])
        np.testing.assert_allclose(cosine(d, -d), -1)

    def test_split_and_observed_frames(self):
        rows = read("forks")
        fitted = [r for r in rows if r["condition"] == "fit"]
        self.assertEqual({int(r["seed"]) for r in fitted}, set(FIT))
        self.assertEqual({int(r["seed"]) for r in self.rows}, set(TEST))
        self.assertFalse(set(FIT) & set(TEST))
        self.assertEqual(len(fitted), 2400)
        self.assertEqual({int(r["v"]) for r in fitted}, {-3, -1, 0, 1, 3})
        self.assertEqual({int(r["speed"]) for r in fitted}, {7, 10, 16})
        for r in rows:
            self.assertEqual(r["left_frame"] + r["right_frame"], "11")
            self.assertLess(abs(float(r["vy"]) - int(r["v"])), 0.001)
            self.assertLess(abs(float(r["y"]) - 384), 0.01)

    def test_margin_reconstruction(self):
        results, swaps, responses = summarize(self.rows)
        self.assertEqual(swaps, json.loads((OUT / "swaps.json").read_text()))
        for name, table in [("results", results), ("responses", responses)]:
            self.assertEqual(
                [{k: str(v) for k, v in r.items()} for r in table], read(name)
            )
        for r in responses:
            self.assertEqual(r["both"], int(r["response"] > abs(r["offset"])))
        chart = decision_data()["normal"]
        self.assertEqual(chart["pred_frozen"], [2, 59, 72])
        self.assertEqual(chart["pred_shared"], [52, 81, 0])
        self.assertEqual(chart["real_frozen"][0], 50)
        self.assertEqual(chart["real_shared"][0], 105)
        with self.assertRaises(ValueError):
            summarize(self.rows[1:])


if __name__ == "__main__":
    unittest.main()
