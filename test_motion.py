"""Independent checks on the motion sweep, frozen probes and diagnostic readout."""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from collect import LEFT, RIGHT, start
from motion import GV, fork, physics, reference
from motion_probes import decode, split, targets
from motion_scores import read_csv, stats
from rooms import arena


class Velocity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.choices = read_csv("choices")
        cls.probes = read_csv("targets")

    def test_engine_commands(self):
        def endpoints(analog):
            points = []
            with arena("original", inspect=True, speed=10, analog=analog) as game:
                for cmd in ([-24], [24]) if analog else (LEFT, RIGHT):
                    start(game, 1)
                    game.make_action(cmd, 42)
                    points.append(
                        tuple(
                            game.get_game_variable(k)
                            for k in (GV.POSITION_Y, GV.VELOCITY_Y)
                        )
                    )
                if analog:
                    hit, threat = reference(game, 1, 10)
                    for v in (-4, 0, 4):
                        fork(game, 1, hit - 7, v)
                        physics(game, 7, v, threat)
            return points

        self.assertEqual(endpoints(False), endpoints(True))

    def test_crossed_conditions(self):
        shots = {}
        for row in self.choices + self.probes:
            self.assertLess(abs(float(row["y"]) - 384), 0.01)
            self.assertLess(abs(float(row["vy"]) - int(row["v"])), 0.001)
            shot_y_vel = float(row["rel_y"]) + float(row["vy"])
            speed = math.hypot(float(row["rel_x"]), shot_y_vel)
            self.assertAlmostEqual(speed, int(row["speed"]), delta=0.001)
            key = row["seed"], row["speed"]
            state = [
                float(row[k]) for k in ("lead", "hit", "shot_x", "shot_y", "rel_x")
            ] + [shot_y_vel]
            baseline = shots.setdefault(key, state)
            self.assertTrue(all(abs(x - y) < 0.01 for x, y in zip(state, baseline)))
        self.assertEqual(len(shots), 340 * 5)

    def test_dodge_tables(self):
        def compare(data, names, prefix=""):
            for table, name in zip(data, names, strict=True):
                rows = [
                    {k: "" if v is None else str(v) for k, v in row.items()}
                    for row in table
                ]
                self.assertEqual(rows, read_csv(prefix + name))

        names = ["heatmap", "contrasts", "reversals"]
        data = stats(self.choices)
        compare(data, names)
        empty = [r for r in data[0] if r["accuracy"] is None]
        self.assertEqual(
            {(r["speed"], r["v"], r["survival"]) for r in empty}, {(16, 0, 0.5)}
        )
        rows = []
        for r, d in zip(self.choices, read_csv("decoded"), strict=True):
            self.assertTrue(all(r[k] == d[k] for k in ("seed", "speed", "v")))
            self.assertEqual(d["probe_fit_overlap"], "0")
            rows.append(r | d)
        extra = stats(rows, ("decoded", "random_sign"))
        compare(extra, names, "decoded_")
        for rule, count in [("jepa", 1), ("decoded", 426), ("random_sign", 426)]:
            pairs = [
                r
                for r in data[2] + extra[2]
                if r["model"] == rule and r["magnitude"] == 4
            ]
            self.assertEqual(sum(r["pairs"] for r in pairs), 426)
            self.assertEqual(sum(r["both_correct"] for r in pairs), count)

    def test_probe_support_and_censoring(self):
        train, tests = split(self.probes)
        ttc = targets(self.probes)[:, -1]
        support = json.loads(Path("velocity/support.json").read_text())
        for k, mask in {"fit": train, **tests}.items():
            self.assertEqual(mask.sum(), support[k]["all"])
            self.assertEqual(np.isfinite(ttc[mask]).sum(), support[k]["hits"])
        for r in read_csv("probes"):
            key = "hits" if r["target"] == "ttc" else "all"
            self.assertEqual(int(r["n"]), support[r["test"]][key])
        self.assertEqual(
            {int(r["speed"]) for r, m in zip(self.probes, train) if m}, {7, 10, 16}
        )
        self.assertEqual(
            {int(r["speed"]) for r, m in zip(self.probes, tests["omitted"]) if m},
            {9, 13},
        )
        self.assertTrue(
            {r["seed"] for r in self.choices}.isdisjoint(r["seed"] for r in self.probes)
        )

    def test_standardization_excludes_test_cases(self):
        x = np.arange(30).reshape(10, 3)
        y = np.arange(10, dtype=float)
        mask = y < 8
        before = decode(x, y, mask)
        x[-1] = 100000
        y[~mask] = np.nan
        np.testing.assert_allclose(before[:-1], decode(x, y, mask)[:-1])


if __name__ == "__main__":
    unittest.main()
