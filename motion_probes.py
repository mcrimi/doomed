"""Read kinematics with new linear probes. Never update a frozen controller."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from frozen import load
from models import KINDS, REPEATS, Predictor
from motion import PROBE_FIT, PROBE_TEST, SPEEDS, VELOCITIES, write
from motion_scores import input_frames, read_csv

SEEN = (7, 10, 16)
TARGETS = ("rel_x", "rel_y", "vy", "shot_y_velocity", "relative_speed", "ttc")
STAGES = ("last", "history", "branches")


@torch.inference_mode()
def encode(values, kind, seed, x):
    torch.manual_seed(seed)
    net = Predictor("jepa" if kind == "random" else kind).eval()
    if kind != "random":
        net.load_state_dict(
            {
                k: torch.from_numpy(values[f"{kind}-{seed}/{k}"])
                for k in net.state_dict()
            }
        )
    # Expose the same 2 x 32 features before rendering for the pixel predictor.
    net.decoder = nn.Identity()
    branches, history = net(x)
    return {
        "last": history[:, -1].numpy(),
        "history": history.flatten(1).numpy(),
        "branches": branches.flatten(1).numpy(),
    }


def decode(x, y, train, shuffle=False):
    # Intercept via centering. Standardize with fit data only.
    z = x.astype(np.float64)
    ref = z[train]
    z = (z - ref.mean(0)) / np.maximum(ref.std(0), 1e-8)
    a = z[train]
    b = y[train]
    if shuffle:
        b = np.random.default_rng(2027).permutation(b, axis=0)
    w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (b - b.mean(0)))
    return z @ w + b.mean(0)


def targets(rows):
    def col(k):
        return np.array([float(r[k]) if r[k] else np.nan for r in rows])

    x, y, v = col("rel_x"), col("rel_y"), col("vy")
    return np.column_stack([x, y, v, y + v, np.hypot(x, y), col("ttc")])


def split(rows):
    expected = [
        (s, p, v) for s in (*PROBE_FIT, *PROBE_TEST) for p in SPEEDS for v in VELOCITIES
    ]
    if [(int(r["seed"]), int(r["speed"]), int(r["v"])) for r in rows] != expected:
        raise ValueError("Inconsistent probe rows")
    test = np.array([int(r["seed"]) in PROBE_TEST for r in rows])
    seen = np.array([int(r["speed"]) in SEEN for r in rows])
    return ~test & seen, {"seen": test & seen, "omitted": test & ~seen}


def metric(y, z):
    error = y - z
    return {
        "r2": float(1 - error @ error / np.sum((y - y.mean()) ** 2)),
        "mae": float(np.mean(abs(error))),
    }


def run(values, x, rows):
    train, tests = split(rows)
    y = targets(rows)
    hits = np.isfinite(y[:, -1])
    fit_views = {a.tobytes() for a in x.numpy()[train]}
    duplicate = np.array([a.tobytes() in fit_views for a in x.numpy()])
    results = []
    examples = [{k: r[k] for k in ("seed", "speed", "v")} for r in rows]

    def probe(kind, stage, seed, features, shuffle=False):
        # Missing TTC is right-censoring. Never score a miss as a 20-tic hit.
        z = np.column_stack(
            [
                decode(features, y[:, :-1], train, shuffle),
                decode(features, y[:, -1], train & hits, shuffle),
            ]
        )
        for j, target in enumerate(TARGETS):
            if kind == "jepa" and stage == "history":
                for i in np.where(tests["seen"] | tests["omitted"])[0]:
                    examples[i][f"{target}_{seed}"] = round(z[i, j], 6)
            for test, mask in tests.items():
                ok = mask & np.isfinite(y[:, j])
                valid = ok & ~duplicate
                q = metric(y[valid, j], z[valid, j])
                results.append(
                    {
                        "kind": kind,
                        "stage": stage,
                        "init": seed,
                        "target": target,
                        "test": test,
                        "n": int(ok.sum()),
                        **metric(y[ok, j], z[ok, j]),
                        "unique_n": int(valid.sum()),
                        "unique_r2": q["r2"],
                        "unique_mae": q["mae"],
                    }
                )

    probe("mean", "constant", 0, np.zeros((len(x), 1)))
    probe("motion", "engine_vy", 0, y[:, 2:3])
    for kind in (*KINDS, "random"):
        for seed in REPEATS:
            reps = encode(values, kind, seed, x)
            for stage in STAGES:
                probe(kind, stage, seed, reps[stage])
            if kind == "jepa":
                probe("shuffle", "history", seed, reps["history"], True)
    write("velocity/probes.csv", results)
    write("velocity/readouts.csv", [r for r in examples if len(r) > 3])
    counts = {}
    for name, mask in {"fit": train, **tests}.items():
        counts[name] = {
            "all": int(mask.sum()),
            "hits": int((mask & hits).sum()),
            "matches_fit": int((mask & duplicate).sum()),
        }
    Path("velocity/support.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)
    for test in tests:
        print(test, *TARGETS)
        for key in dict.fromkeys((r["kind"], r["stage"]) for r in results):
            q = [
                r
                for r in results
                if (r["kind"], r["stage"]) == key and r["test"] == test
            ]
            print(
                *key,
                *[
                    round(np.mean([r["r2"] for r in q if r["target"] == t]), 3)
                    for t in TARGETS
                ],
            )


if __name__ == "__main__":
    torch.set_num_threads(2)
    values = load()
    rows = read_csv("targets")
    run(values, input_frames(values)[-len(rows) :], rows)
