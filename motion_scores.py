"""Score the 45-cell grid and paired changes in the availability of a dodge."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
from pathlib import Path

import numpy as np
import torch

from frozen import load, scores
from motion import DECISIONS, HISTORY, SPEEDS, VELOCITIES, write

RULES = ("ridge", "direct", "pixel", "blind", "jepa", "paired", "follow", "reverse")
DRAWS = 4096


def read_csv(name):
    with Path("velocity", name + ".csv").open() as file:
        return list(csv.DictReader(file))


def input_frames(values):
    with np.load(HISTORY) as f:
        return torch.tensor(f["frames"].astype("float32")) / 4080 - torch.from_numpy(
            values["mean"]
        )


def choose(values, x, rows):
    all_scores = scores(values, x)
    velocity = np.array([int(r["v"]) for r in rows])
    all_scores["follow"] = np.stack([velocity, -velocity], 1)
    all_scores["reverse"] = -all_scores["follow"]
    for key, s in all_scores.items():
        if not np.isfinite(s).all():
            raise ValueError("Nonfinite score")
        for row, (a, b) in zip(rows, s, strict=True):
            row[key] = "L" if a > b else "R" if a < b else "="
    return rows


def rate(a):
    return float(a.mean()) if a.size else None


def stats(rows, rules=RULES):
    expected = [(s, p, v) for s in DECISIONS for p in SPEEDS for v in VELOCITIES]
    if [(int(r["seed"]), int(r["speed"]), int(r["v"])) for r in rows] != expected:
        raise ValueError("Missing or misaligned fork")
    shape = (len(DECISIONS), len(SPEEDS), len(VELOCITIES))

    def col(key):
        return np.array([int(r[key]) for r in rows]).reshape(shape)

    left, right = col("left"), col("right")
    dec = left != right
    cells, comparisons, reversals = [], [], []
    rng = np.random.default_rng(2027)
    idx = rng.integers(len(DECISIONS), size=(DRAWS, len(DECISIONS)))

    def fraction_delta(numer, denom):
        counts = denom[idx].sum(axis=1)
        return np.divide(
            numer[idx].sum(axis=1),
            counts,
            out=np.full(len(idx), np.nan),
            where=counts > 0,
        )

    for model in rules:
        choices = np.array([{"L": 1, "R": -1, "=": 0}[r[model]] for r in rows]).reshape(
            shape
        )
        outcome = np.where(
            choices == 1, left, np.where(choices == -1, right, (left + right) / 2)
        )
        for j, speed in enumerate(SPEEDS):
            side = (left - right)[:, j]
            good = outcome[:, j]
            any_move = np.maximum(left, right)[:, j]
            decisive = dec[:, j]
            for k, v in enumerate(VELOCITIES):
                y = good[:, k]
                mask = decisive[:, k]
                cells.append(
                    {
                        "model": model,
                        "speed": speed,
                        "v": v,
                        "n": len(y),
                        "decisive": int(mask.sum()),
                        "successes": y[mask].sum(),
                        "accuracy": rate(y[mask]),
                        "survival": rate(y),
                        "ceiling": rate(any_move[:, k]),
                        "left_only": int((side[:, k] == 1).sum()),
                        "right_only": int((side[:, k] == -1).sum()),
                    }
                )
            # The unit of resampling is one seed containing both velocity signs and rest.
            rest = VELOCITIES.index(0)
            extreme = [0, len(VELOCITIES) - 1]
            baseline = rate(good[:, rest][decisive[:, rest]])
            moving = rate(good[:, extreme][decisive[:, extreme]])
            draws = fraction_delta(
                (good[:, extreme] * decisive[:, extreme]).sum(1),
                decisive[:, extreme].sum(1),
            ) - fraction_delta(good[:, rest] * decisive[:, rest], decisive[:, rest])
            ci = (
                np.nanquantile(draws, [0.025, 0.975])
                if np.isfinite(draws).any()
                else (None, None)
            )
            comparisons.append(
                {
                    "model": model,
                    "speed": speed,
                    "rest": baseline,
                    "moving": moving,
                    "delta": moving - baseline
                    if baseline is not None and moving is not None
                    else None,
                    "lo": ci[0],
                    "hi": ci[1],
                }
            )
            for v in range(1, 5):
                lo, hi = rest - v, rest + v
                flip = (side[:, lo] * side[:, hi]) == -1
                pair = good[flip, lo] * good[flip, hi]
                reversals.append(
                    {
                        "model": model,
                        "speed": speed,
                        "magnitude": v,
                        "pairs": int(flip.sum()),
                        "both_correct": pair.sum(),
                        "rate": rate(pair),
                        "changed": int(
                            (choices[flip, j, lo] != choices[flip, j, hi]).sum()
                        ),
                    }
                )
    return cells, comparisons, reversals


if __name__ == "__main__":
    torch.set_num_threads(2)
    values = load()
    rows = read_csv("forks")
    x = input_frames(values)[: len(rows)]
    # Keep only observations needed for review, no frames in version control.
    rows = choose(values, x, rows)
    write("velocity/choices.csv", rows)
    for key, data in zip(["heatmap", "contrasts", "reversals"], stats(rows)):
        write("velocity/" + key + ".csv", data)
