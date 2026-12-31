"""Fresh scenes for all two-turn paths, plus missing single-turn training data."""

import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from plan_catch import scene
from plan_data import NFIT, NTEST, ROOT, START, arena, doom_scene, write

EXTRA = ("R2", "R4", "R6", "R8")
GRID = tuple(f"B{i}{j}" for i, j in combinations(range(1, 10), 2))
NEW = {"doom": 7860, "catch": 8660}


def collect(job):
    domain, seeds, menus = job
    if domain == "catch":
        results = [scene(seed, menus) for seed in seeds]
    else:
        with arena("original", inspect=True, speed=10, analog=True) as game:
            results = [doom_scene(game, seed, menus) for seed in seeds]
    if menus == GRID:
        return [(rows, h, None) for rows, h, _ in results]
    return results


def read_grid(domain):
    with (ROOT / f"{domain}_grid.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = [
        (start + i, k)
        for start, n, menus in [
            (START[domain], NFIT, EXTRA),
            (NEW[domain], NTEST, GRID),
        ]
        for i in range(n)
        for k in menus
    ]
    if [(int(r["seed"]), r["menu"]) for r in rows] != expected:
        raise ValueError("Reversal grid drift")
    return rows


def run(domain):
    jobs = []
    for start, n, menus in [(START[domain], NFIT, EXTRA), (NEW[domain], NTEST, GRID)]:
        jobs.extend(
            (domain, range(i, i + 10), menus) for i in range(start, start + n, 10)
        )
    rows = []
    contexts = []
    frames = []
    with np.load(ROOT / f"{domain}_views.npz") as f:
        prev = f["history"]
    train = {x.tobytes() for x in prev[:NFIT]}
    previous_test = {x.tobytes() for x in prev[NFIT:]}
    with ProcessPoolExecutor(4) as pool:
        for chunk in pool.map(collect, jobs):
            for records, x, future in chunk:
                if len(contexts) < NFIT:
                    if not np.array_equal(x, prev[len(contexts)]):
                        raise ValueError("Training view mismatch")
                    frames.append(future)
                contexts.append(x)
                for r in records:
                    r["fit_match"] = int(x.tobytes() in train)
                    r["previous_test"] = int(x.tobytes() in previous_test)
                    rows.append(r)
            if len(contexts) % 200 == 0:
                print(domain, len(contexts), flush=True)
    write(ROOT / f"{domain}_grid.csv", rows)
    np.savez_compressed(
        ROOT / f"{domain}_grid_views.npz",
        history=np.stack(contexts),
        future=np.concatenate(frames),
    )
    print("Verified rows", len(read_grid(domain)), flush=True)


if __name__ == "__main__":
    for d in ("catch", "doom"):
        run(d)
