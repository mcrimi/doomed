"""Run the four conditions with locked controllers. No fitting code in this path."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from dataset import example
from frozen import load, scores
from override import END, play
from rooms import CONDITIONS, arena, check_rooms

SEEDS = range(2048, 2304)
POLICIES = ["idle", "moving"]


def run_cell(name):
    values = load()
    alarm = (values["center"], values["alarm"])
    known = set(Path("transfer/train_histories.txt").read_text().splitlines())
    torch.set_num_threads(1)
    rows = []
    views = []
    with arena(name) as game:
        for policy in POLICIES:
            moving = policy == "moving"
            for seed in SEEDS:
                base, tic, live, view = play(game, seed, moving, alarm)
                _, _, death, context, _, timed, _ = example(game, seed, moving)
                if int(death > END) != base:
                    raise ValueError(f"Base death mismatch {seed}")
                for task, when, y, frames in [
                    (
                        "alarm",
                        tic,
                        live,
                        None
                        if view is None
                        else np.rint(view * 4080).astype(np.uint16),
                    ),
                    ("warning", death - 7, timed, context),
                ]:
                    rows.append(
                        {
                            "condition": name,
                            "policy": policy,
                            "seed": seed,
                            "task": task,
                            "death": death,
                            "tic": when,
                            "base": base if task == "alarm" else 0,
                            "left": y[0],
                            "right": y[1],
                            "overlap": int(
                                hashlib.sha256(frames.tobytes()).hexdigest() in known
                            )
                            if frames is not None
                            else None,
                        }
                    )
                    views.append(
                        frames.reshape(3, 3600)
                        if frames is not None
                        else np.zeros((3, 3600), dtype=np.uint16)
                    )
            print(name, policy, "collected", flush=True)
    x = torch.tensor(np.stack(views).astype("float32")) / 4080 - torch.from_numpy(
        values["mean"]
    )
    for key, pred in scores(values, x).items():
        if not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite {key} scores")
        for row, (left, right) in zip(rows, pred):
            row[key] = (
                ""
                if row["tic"] is None
                else "L"
                if left > right
                else "R"
                if right > left
                else "="
            )
    return rows


if __name__ == "__main__":
    check_rooms()
    load()
    with ProcessPoolExecutor(4) as pool:
        rows = [r for result in pool.map(run_cell, CONDITIONS) for r in result]
    with Path("transfer/trials.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} paired decisions")
