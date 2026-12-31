"""Descriptive sensitivity to which four of the 36 schedules make the benchmark."""

import csv
from itertools import combinations

import numpy as np

from motion import write
from plan_data import ROOT, TEST


def audit(domain):
    with (ROOT / f"{domain}_grid_schedules.csv").open() as f:
        rows = list(csv.DictReader(f))
    indices = np.array(list(combinations(range(len(rows)), 4)))
    original = [i for i, r in enumerate(rows) if r["menu"] in TEST]
    den = np.array([int(r["decisive"]) for r in rows])
    for scope in ("original", "expanded"):
        diff = np.array(
            [float(r[scope + "_jepa"]) - float(r[scope + "_direct"]) for r in rows]
        )
        changes = diff[indices].sum(1) / den[indices].sum(1)
        first = diff[original].sum() / den[original].sum()
        yield {
            "task": domain,
            "coverage": scope,
            "panels": len(changes),
            "full": diff.sum() / den.sum(),
            "first_four": first,
            "positive": int((changes > 0).sum()),
            "negative": int((changes < 0).sum()),
            "equal": int((changes == 0).sum()),
            "at_or_below_first": int((changes <= first).sum()),
            "p05": np.quantile(changes, 0.05),
            "median": np.median(changes),
            "p95": np.quantile(changes, 0.95),
        }


if __name__ == "__main__":
    write(
        ROOT / "panels.csv", [r for domain in ("doom", "catch") for r in audit(domain)]
    )
