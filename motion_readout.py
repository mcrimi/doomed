"""Exploratory check: continue in the direction decoded by the history probe."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch

from frozen import load
from models import REPEATS
from motion import write
from motion_probes import decode, encode, split, targets
from motion_scores import input_frames, read_csv, stats


def main():
    torch.set_num_threads(2)
    values = load()
    x = input_frames(values)
    rows = read_csv("choices")
    labels = read_csv("targets")
    n = len(rows)
    fit, _ = split(labels)
    mask = np.r_[np.zeros(n, dtype=bool), fit]
    vy = np.r_[np.full(n, np.nan), targets(labels)[:, 2]]
    fit_views = {a.tobytes() for a in x.numpy()[mask]}
    decoded = [
        {
            "seed": r["seed"],
            "speed": r["speed"],
            "v": r["v"],
            "probe_fit_overlap": int(a.tobytes() in fit_views),
        }
        for r, a in zip(rows, x.numpy()[:n], strict=True)
    ]
    for kind, rule in [("jepa", "decoded"), ("random", "random_sign")]:
        predictions = []
        for seed in REPEATS:
            features = encode(values, kind, seed, x)["history"]
            predictions.append(decode(features, vy, mask)[:n])
        for r, details, value in zip(
            rows, decoded, np.mean(predictions, axis=0), strict=True
        ):
            side = "L" if value > 0 else "R" if value < 0 else "="
            details[f"{kind}_vy"] = round(value, 7)
            details[rule] = side
            r[rule] = side
    write("velocity/decoded.csv", decoded)
    for key, data in zip(
        ["heatmap", "contrasts", "reversals"], stats(rows, ("decoded", "random_sign"))
    ):
        write("velocity/decoded_" + key + ".csv", data)


if __name__ == "__main__":
    main()
