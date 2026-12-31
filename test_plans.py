"""Behavioral checks for the simulator branches and matched training comparisons."""

import csv
import json
import unittest

import numpy as np
import torch

from plan_catch import reflect, scene
from plan_data import NFIT, ROOT, START, TEST, TRAIN, codes, doom_scene, read
from plan_eval import average_precision, coverage, matching, rates
from plan_train import Policy, actions, forecast_loss
from reversal_data import GRID, read_grid
from reversal_eval import summarize
from reversal_train import menus
from rooms import arena


class Plans(unittest.TestCase):
    def test_sample_replays(self):
        inputs = {domain: read(domain) for domain in START}
        with arena("original", inspect=True, speed=10, analog=True) as game:
            for domain in START:
                base = inputs[domain]
                for i in [0, NFIT]:
                    seed = START[domain] + i
                    rows = (
                        doom_scene(game, seed)[0]
                        if domain == "doom"
                        else scene(seed)[0]
                    )
                    expected = [r for r in base if int(r["seed"]) == seed]
                    for a, b in zip(rows, expected, strict=True):
                        self.assertTrue(all(str(x) == b[k] for k, x in a.items()))
        np.testing.assert_equal(
            reflect(np.array([0, 1, 38, 39, 75])), [2, 1, 38, 37, 1]
        )

    def test_schedules(self):
        np.testing.assert_equal(codes("B25"), [1, 1, -1, -1, -1, 1, 1, 1, 1, 1])
        np.testing.assert_equal(codes("W"), [0] + [1] * 9)
        self.assertEqual(len({tuple(codes(m)) for m in GRID}), 36)
        self.assertTrue(set(GRID).isdisjoint(TRAIN))
        a = actions(TRAIN)[:, 0]
        b = actions([m for i in range(9) for m in menus(i)])[:, 0]
        self.assertEqual(torch.linalg.matrix_rank(a), 6)
        self.assertEqual(torch.linalg.matrix_rank(b), 10)
        self.assertEqual(len(set(menus(5))), 7)

    def test_policy_symmetry_and_no_plan(self):
        net = Policy().eval()
        x = torch.randn(4, 3, 1200)
        a = actions(TEST)
        p = net(x, a, "direct")[0]
        torch.testing.assert_close(p.flip(2), net(x, -a, "direct")[0])
        torch.testing.assert_close(p, net(x, a.expand(4, -1, -1, -1), "direct")[0])
        blind = net(x, a, "history")[0]
        torch.testing.assert_close(blind, blind[:, :1].expand_as(blind))
        blank = net(x, a, "plan")[0]
        torch.testing.assert_close(blank, blank[:1].expand_as(blank))

    def test_masked_targets(self):
        z = torch.randn(3, 2, 2, 2, 32, requires_grad=True)
        frames = torch.randn_like(z)
        valid = torch.ones_like(z[..., 0], dtype=torch.bool)
        valid[0, ..., 1] = False
        for k in ("shuffle", "jepa", "pixel"):
            loss = forecast_loss(k, z, torch.nn.Identity(), frames, valid, 1)
            altered = frames.clone()
            altered[~valid] = 10000
            torch.testing.assert_close(
                loss, forecast_loss(k, z, torch.nn.Identity(), altered, valid, 1)
            )

    def test_pair_weights_and_ties(self):
        rows = [
            {"v": "1", "lead": "8", "menu": "B17", "L": str(y), "R": str(1 - y)}
            for y in (0, 1, 1, 1)
        ]
        w, pairs = matching(rows, np.ones(4, bool))
        self.assertEqual(pairs.tolist(), [[0, 1]])
        self.assertAlmostEqual(w[0], sum(w[1:]))
        np.testing.assert_equal(rates(rows, np.zeros((4, 1, 2))), np.full((4, 1), 0.5))
        self.assertEqual(average_precision(np.array([0, 1, 1]), np.ones(3)), 2 / 3)

    def test_support(self):
        for d in START:
            self.assertEqual(
                coverage(d), json.loads((ROOT / f"{d}_support.json").read_text())
            )
            self.assertTrue(coverage(d)["usable"])
            self.assertEqual(coverage(d)["H_W"]["flips"], 0)

    def test_followup(self):
        for domain in START:
            rows = read_grid(domain)
            self.assertEqual(len(rows), 35200)
            for name, table in zip(
                ("metrics", "intervals", "schedules"), summarize(domain), strict=True
            ):
                with (ROOT / f"{domain}_grid_{name}.csv").open() as f:
                    saved = list(csv.DictReader(f))
                self.assertEqual(len(saved), len(table))
                for a, b in zip(saved, table, strict=True):
                    for k, v in b.items():
                        if isinstance(v, str):
                            self.assertEqual(a[k], v)
                        else:
                            self.assertAlmostEqual(float(a[k]), float(v), places=10)

    def test_menu_sensitivity(self):
        from schedule_audit import audit

        for d in START:
            for summary in audit(d):
                self.assertEqual(summary["panels"], 58905)
                self.assertEqual(
                    sum(summary[k] for k in ("positive", "negative", "equal")), 58905
                )
                if d == "catch" and summary["coverage"] == "expanded":
                    self.assertEqual(summary["negative"], 58905)
