"""Finite-grid sampling risk for paired policies. Only NumPy and the 09 archive."""

import csv
import json
import math
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "plans"
GRID = tuple(f"B{i}{j}" for i, j in combinations(range(1, 10), 2))
ORDER = sorted(range(36), key=lambda i: (int(GRID[i][2]) - int(GRID[i][1]), GRID[i]))
DRAWS = 20000
GROUPS = 4
SEEDS = {"I": 2029, "R": 2030}


def load_grid():
    """Integer half-success units keep exact ties at the policy decision threshold."""
    names = []
    columns = []
    for task, start in [("doom", 7860), ("catch", 8660)]:
        with (ROOT / f"{task}_grid.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if int(r["seed"]) >= start]
        if [(int(r["seed"]), r["menu"]) for r in rows] != [
            (s, k) for s in range(start, start + 800) for k in GRID
        ]:
            raise ValueError("Unexpected test grid")
        y = np.array([[int(r[k]) for k in ("L", "R")] for r in rows]).reshape(
            800, 36, 2
        )
        with np.load(ROOT / f"{task}_grid_margins.npz", allow_pickle=False) as file:
            scores = {k: file[k] for k in file}
        wins = {}
        for key, arr in scores.items():
            if arr.shape != (3, 800, 36) or not np.isfinite(arr).all():
                raise ValueError("Incomplete margins")
            # 2 * selected outcome, including half-credit ties.
            sign = np.sign(arr.mean(axis=0)).astype(int)
            wins[key] = y.sum(2) + sign * (y[:, :, 0] - y[:, :, 1])
        for scope, kind in product(("original", "expanded"), ("jepa", "projection")):
            names.append((task, scope, kind))
            columns.append(wins[f"{scope}_{kind}"] - wins[f"{scope}_direct"])
    return names, np.stack(columns, axis=-1)[:, ORDER].reshape(800, GROUPS, 9, -1)


def classify(total, n):
    """One unit in total is half a win. 0.50 percentage points = n/100 units."""
    return (total * 100 > n).astype(int) - (total * 100 < -n).astype(int)


def variance(x):
    """Exact variance of sampled totals in half-success units. All designs unbiased."""
    n, g, m, _ = x.shape
    across = x.sum(0).astype(float)
    u = g * (g * m - g) / (g * m - 1) * across.var(axis=(0, 1))
    fixed = across.var(axis=1).sum(0)
    independent = x.var(axis=2).sum(axis=(0, 1))
    # Two different scenes draw the same schedule with probability p in a group.
    # Conditional on differing, every ordered pair of distinct schedules is equally likely.
    q, r = divmod(n, m)
    p = (r * q * (q + 1) + (m - r) * q * (q - 1)) / (n * (n - 1))
    rho = (m * p - 1) / (m - 1)
    rotation = independent + rho * (fixed - independent)
    return {"U": u, "S": fixed, "I": independent, "R": np.maximum(0, rotation)}


def fixed_panels(x):
    _, g, m, c = x.shape
    totals = x.sum(0).reshape(g * m, c)
    for key, panels in [
        ("U", combinations(range(g * m), g)),
        ("S", product(*(range(a * m, (a + 1) * m) for a in range(g)))),
    ]:
        yield key, totals[np.array(list(panels))].sum(1)


def assignments(rng, kind, batch, n, g, m):
    shape = (batch, g, n)
    if kind == "I":
        return rng.integers(m, size=shape)
    if kind != "R":
        raise ValueError(kind)
    # Permuting a balanced multiset of assignments is equivalent to permuting scenes.
    perm = rng.permuted(np.broadcast_to(np.arange(m), (batch, g, m)), axis=2)
    return rng.permuted(perm[:, :, np.arange(n) % m], axis=2)


def simulated_totals(x, kind):
    rng = np.random.Generator(np.random.PCG64(SEEDS[kind]))
    n, g, m, c = x.shape
    result = np.empty((DRAWS, c), dtype=np.int64)
    for a in range(0, DRAWS, 100):
        b = min(100, DRAWS - a)
        idx = assignments(rng, kind, b, n, g, m)
        result[a : a + b] = x[
            np.arange(n)[None, None, :], np.arange(g)[None, :, None], idx
        ].sum((1, 2))
    return result


def analyze():
    names, x = load_grid()
    n, g, m, _ = x.shape
    budget = n * g
    total = x.sum((0, 1, 2))
    answer = classify(total, budget * m)
    target_pp = 50 * total / (budget * m)
    exact = variance(x)
    records = []
    averages = {}
    for design, obs in (
        *fixed_panels(x),
        *((k, simulated_totals(x, k)) for k in SEEDS),
    ):
        pred = classify(obs, budget)
        error = pred != answer
        rmse = 50 * np.sqrt(exact[design]) / budget
        check = np.sqrt(np.mean((50 * obs / budget - target_pp) ** 2, axis=0))
        if design in ("U", "S"):
            np.testing.assert_allclose(check, rmse, atol=1e-10)
        metrics = {
            "rmse_pp": rmse,
            "observed_rmse_pp": check,
            "error": error.mean(0),
            "reversed": (pred * answer == -1).mean(0),
            "missed": ((pred == 0) & error).mean(0),
            "false_winner": ((answer == 0) & error).mean(0),
            "always_tie": (answer != 0).astype(float),
        }
        averages[design] = {k: float(a.mean()) for k, a in metrics.items()}
        for j, (task, scope, model) in enumerate(names):
            records.append(
                {
                    "design": design,
                    "task": task,
                    "coverage": scope,
                    "model": model,
                    "panels": len(obs),
                    "full_gap_pp": target_pp[j],
                    "winner": ("direct", "tie", model)[answer[j] + 1],
                    **{k: v[j] for k, v in metrics.items()},
                }
            )
    comparisons = {}
    for ref, cut in [("U", 0.25), ("S", 0.25), ("I", 0.05)]:
        reduction = 1 - averages["R"]["rmse_pp"] / averages[ref]["rmse_pp"]
        delta = averages["R"]["error"] - averages[ref]["error"]
        upper = delta + math.sqrt(
            (1 + int(ref == "I")) * math.log(3 / 0.01) / (2 * DRAWS)
        )
        comparisons[ref] = {
            "rmse_reduction": reduction,
            "required": cut,
            "error_change": delta,
            "upper99": upper,
            "passes": reduction >= cut and upper <= 0.02,
        }
    return records, {
        "mean": averages,
        "rotation_vs": comparisons,
        "adopt_rotation": all(a["passes"] for a in comparisons.values()),
    }


if __name__ == "__main__":
    start = time.process_time()
    table, summary = analyze()
    with (ROOT / "sampling.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    (ROOT / "sampling.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2))
    print(f"{time.process_time() - start:.2f} CPU seconds")
