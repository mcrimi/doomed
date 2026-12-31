"""E11. Compare equal-cost evaluation panels using only archived correctness flags."""

import csv
import json
import math
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np

from sampling import classify, variance

OUT = Path(__file__).resolve().parent / "external"
DRAWS = 20000
TASKS = {"digits": (10000, 1100, "confirmatory"), "xnli": (5010, 1200, "exploratory")}
U = np.array(list(combinations(range(15), 3)))
S = np.array(list(product(range(0, 15, 3), range(1, 15, 3), range(2, 15, 3))))
C = list(combinations(range(3), 2))


def read(task):
    with np.load(OUT / f"{task}.npz", allow_pickle=False) as f:
        correct = f["correct"]
        models = f["models"].tolist()
        variants = f["variants"].tolist()
    if (
        correct.shape != (TASKS[task][0], 15, 3)
        or correct.dtype != bool
        or len(set(models)) != 3
        or variants != sorted(set(variants))
        or len(variants) != 15
    ):
        raise ValueError("Unexpected grid")
    return correct.astype(np.int8), models, variants


def exact(grid):
    # Rows × variant × contrast, one unit per extra correct answer.
    n, k, c = grid.shape
    groups = grid.reshape(n, 5, 3, c).swapaxes(1, 2)
    res = variance(groups)
    res["J"] = res["I"]
    res["I"] = 3 * (k - 3) / (k - 1) * grid.var(axis=1).sum(0)
    return {key: 100 * np.sqrt(vals) / (3 * n) for key, vals in res.items()}


def indices(kind, rng, batch, n):
    if kind in ("I", "J"):
        return rng.integers(len(U if kind == "I" else S), size=(batch, n))
    if kind != "R" or n % 5:
        raise ValueError("Unbalanced strata")
    # In the product S, the first stratum is the most significant base-five digit.
    base = np.broadcast_to(np.arange(n, dtype=np.int32) % 5, (batch, n))
    return sum(scale * rng.permuted(base, axis=1) for scale in (25, 5, 1))


def totals(grid, panels, kind, seed, draws=DRAWS):
    if kind in ("U", "S"):
        return grid.sum(0)[panels].sum(1)
    n, _, c = grid.shape
    rng = np.random.default_rng(seed)
    # Sum the three contributions once per possible panel and row.
    table = sum(grid[:, panels[:, j], :] for j in range(3))
    obs = np.empty((draws, c), dtype=np.int64)
    for a in range(0, draws, 64):
        b = min(64, draws - a)
        ids = indices(kind, rng, b, n)
        obs[a : a + b] = table[np.arange(n)[None, :], ids].sum(axis=1)
    return obs


def assess(task):
    correct, models, variants = read(task)
    n, seed, status = TASKS[task]
    gaps = np.stack([correct[:, :, j] - correct[:, :, i] for i, j in C], axis=2)
    ref = gaps.sum((0, 1))
    target = classify(2 * ref, n * 15)
    truth = 100 * ref / (n * 15)
    rmse = exact(gaps)
    # Keep all contrasts together when permuting variant identities.
    perm = np.random.default_rng(seed + 4).permuted(
        np.broadcast_to(np.arange(15), (n, 15)), axis=1
    )
    null = exact(gaps[np.arange(n)[:, None], perm])
    np.testing.assert_allclose(null["I"], rmse["I"], atol=1e-10)
    means = {}
    rows = []
    for key, offset in [("U", 0), ("I", 1), ("S", 0), ("J", 2), ("R", 3)]:
        estimate = totals(gaps, U if key in ("U", "I") else S, key, seed + offset)
        pred = classify(2 * estimate, n * 3)
        error = pred != target
        check = np.sqrt(np.mean((100 * estimate / (3 * n) - truth) ** 2, axis=0))
        if offset == 0:
            np.testing.assert_allclose(check, rmse[key], atol=1e-10)
        fields = {
            "rmse_pp": rmse[key],
            "audit_rmse_pp": check,
            "permuted_rmse_pp": null[key],
            "error": error.mean(0),
            "reversed": (target * pred == -1).mean(0),
            "missed": ((pred == 0) & error).mean(0),
            "false_winner": ((target == 0) & error).mean(0),
        }
        means[key] = {k: float(v.mean()) for k, v in fields.items()}
        for p, (i, j) in enumerate(C):
            rows.append(
                {
                    "task": task,
                    "status": status,
                    "design": key,
                    "panels": len(estimate),
                    "first": models[i],
                    "second": models[j],
                    "gap_pp": truth[p],
                    "verdict": (models[i], "tie", models[j])[target[p] + 1],
                    **{k: v[p] for k, v in fields.items()},
                }
            )
    contrasts = {}
    for method, baseline in [("I", "U"), ("J", "S"), ("R", "S"), ("R", "J")]:
        a, b = means[method], means[baseline]
        delta = a["error"] - b["error"]
        margin = math.sqrt(
            (1 + int(baseline == "J")) * math.log(8 / 0.01) / (2 * DRAWS)
        )
        gain = b["rmse_pp"] - a["rmse_pp"]
        contrasts[f"{method}-{baseline}"] = {
            "gain_pp": gain,
            "fraction": gain / b["rmse_pp"] if b["rmse_pp"] > 0 else None,
            "delta_error": delta,
            "upper99": delta + margin,
        }
    primary = contrasts["I-U"]
    meets = (
        primary["fraction"] is not None
        and primary["fraction"] >= 0.25
        and primary["upper99"] <= 0.02
    )
    summary = {
        "status": status,
        "items": n,
        "coverage": n * 3,
        "accuracy": dict(zip(models, correct.mean((0, 1)), strict=True)),
        "variants": variants,
        "means": means,
        "comparisons": contrasts,
        "numerical_thresholds_met": meets,
        "qualifies": meets and status == "confirmatory",
    }
    return rows, summary


def main():
    table = []
    report = {}
    for task in TASKS:
        rows, report[task] = assess(task)
        table.extend(rows)
        print(
            task, report[task]["status"], report[task]["comparisons"]["I-U"], flush=True
        )
    report["replication"] = all(report[k]["qualifies"] for k in TASKS)
    with (OUT / "risks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    (OUT / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    start = time.process_time()
    main()
    print("CPU seconds", time.process_time() - start)
