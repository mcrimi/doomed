"""Validate the shipped game against every recorded branch, without training."""

import csv
import unittest

from make_play import ROOT, build, pack


class DuelArchive(unittest.TestCase):
    def test_offline_build(self):
        page = (ROOT / "play.html").read_text()
        self.assertEqual(build(), page)
        self.assertEqual(page.count("data:font/woff2;base64,"), 2)
        self.assertNotIn("<script src=", page)

    def test_every_branch(self):
        data = {(seed, speed): rest for seed, speed, *rest in pack()}
        self.assertEqual(len(data), 800)
        count = decisive = 0
        with (ROOT / "velocity/choices.csv").open() as source:
            for row in csv.DictReader(source):
                v = int(row["v"])
                z, x, vz, vx, entries = data[int(row["seed"]), int(row["speed"])]
                bits = int(entries[4 - v])
                self.assertEqual(bool(bits & 1), row["left"] == "1")
                self.assertEqual(bool(bits & 2), row["right"] == "1")
                self.assertEqual(bool(bits & 4), row["jepa"] == "R")
                self.assertAlmostEqual(z, float(row["shot_x"]) + 416, delta=0.011)
                self.assertAlmostEqual(x, 384 - float(row["shot_y"]), delta=0.011)
                self.assertAlmostEqual(vz, float(row["rel_x"]), delta=0.011)
                self.assertAlmostEqual(
                    vx, -float(row["rel_y"]) - float(row["vy"]), delta=0.011
                )
                count += 1
                decisive += row["left"] != row["right"]
        self.assertEqual((count, decisive), (7200, 2853))
        self.assertEqual(data[2304, 10][-1], "111100222")
