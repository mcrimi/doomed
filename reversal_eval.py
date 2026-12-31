"""Scores for all distinct two-turn schedules on fresh test scenes."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys

import numpy as np

from models import REPEATS
from motion import write
from plan_data import NFIT, NTEST, ROOT, TEST
from plan_eval import matching, values
from reversal_data import EXTRA, GRID, read_grid


def summarize(domain):
    rows = read_grid(domain)[NFIT * len(EXTRA) :]
    y = values(rows)
    good = y[:, 0] != y[:, 1]
    clean = np.array([r["fit_match"] == r["previous_test"] == "0" for r in rows])
    with np.load(ROOT / f"{domain}_grid_margins.npz", allow_pickle=False) as f:
        keys = list(f)
        scores = np.stack([f[k] for k in keys], axis=-1)
    if (
        scores.shape != (len(REPEATS), NTEST, len(GRID), len(keys))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid scores")
    sample = np.random.default_rng(2027).integers(NTEST, size=(4096, NTEST))
    counts = np.stack([np.bincount(s, minlength=NTEST) for s in sample]).astype(float)
    metrics = []
    intervals = []
    by_schedule = []
    old = np.tile(np.isin(GRID, TEST), NTEST)
    subsets = {"all": np.ones_like(old), "four": old, "other32": ~old, "fresh": clean}
    for init, p in [("ensemble", scores.mean(0)), *zip(REPEATS, scores)]:
        sign = np.sign(p.reshape(len(rows), len(keys)))
        win = np.where(
            sign > 0,
            y[:, 0, None],
            np.where(sign < 0, y[:, 1, None], y.mean(1)[:, None]),
        )
        for subset, mask in subsets.items():
            valid = good & mask
            mass = valid.reshape(NTEST, -1).sum(1)
            weights, pairs = matching(rows, valid)
            correct = (win * valid[:, None]).reshape(NTEST, len(GRID), len(keys)).sum(1)
            acc = correct.sum(0) / mass.sum()
            for j, key in enumerate(keys):
                metrics.append(
                    {
                        "init": init,
                        "subset": subset,
                        "model": key,
                        "decisive": int(valid.sum()),
                        "seeds": int((mass > 0).sum()),
                        "correct": correct[:, j].sum(),
                        "accuracy": acc[j],
                        "survival": win[mask, j].mean(),
                        "balanced": np.average(win[:, j], weights=weights),
                        "pairs": len(pairs),
                        "both": (win[pairs[:, 0], j] * win[pairs[:, 1], j]).sum(),
                    }
                )
            if init != "ensemble":
                continue
            rate = (counts @ correct) / (counts @ mass)[:, None]
            for j, key in enumerate(keys):
                scope, kind = key.split("_")
                references = [scope + "_direct", scope + "_jepa"]
                if scope == "expanded":
                    references.append("original_" + kind)
                for ref in references:
                    if ref == key:
                        continue
                    i = keys.index(ref)
                    lo, hi = np.quantile(rate[:, j] - rate[:, i], [0.025, 0.975])
                    intervals.append(
                        {
                            "subset": subset,
                            "model": key,
                            "vs": ref,
                            "delta": acc[j] - acc[i],
                            "lo": lo,
                            "hi": hi,
                        }
                    )
        if init == "ensemble":
            for k, menu in enumerate(GRID):
                decide = good[k :: len(GRID)]
                hits = win[k :: len(GRID)][decide].sum(0)
                by_schedule.append(
                    {
                        "menu": menu,
                        "decisive": int(decide.sum()),
                        **dict(zip(keys, hits, strict=True)),
                    }
                )
    return metrics, intervals, by_schedule


if __name__ == "__main__":
    for name in sys.argv[1:] or ("doom", "catch"):
        for title, table in zip(
            ("metrics", "intervals", "schedules"), summarize(name), strict=True
        ):
            write(ROOT / f"{name}_grid_{title}.csv", table)
