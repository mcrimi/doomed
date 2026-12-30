"""Experiment 05. Collect the state each action actually reaches at +4."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from collect import start
from dataset import HORIZON, rgb
from frozen import fingerprint, load
from models import REPEATS
from motion import VELOCITIES, fork, hurt, physics, reference, write
from rooms import arena

OUT = Path("decision")
FIT = range(2644, 2804)
TEST = range(2804, 3060)
CHECKS = {"normal": 10, "fast": 13, "alternate": 10}
FIT_V = (-3, -1, 0, 1, 3)


def export_targets():
    """One-time export from 01 checkpoints, verified against deployed online networks."""
    base = load()
    values = {}
    for seed in REPEATS:
        run = torch.load(
            f"weights/jepa-{seed}.pt", map_location="cpu", weights_only=True
        )
        np.testing.assert_array_equal(run["mean"].numpy(), base["mean"])
        for name, tensor in run["model"].items():
            np.testing.assert_array_equal(tensor.numpy(), base[f"jepa-{seed}/{name}"])
        for name, tensor in run["target"].items():
            values[f"{seed}/{name}"] = tensor.numpy()
    np.savez_compressed(OUT / "targets.npz", **values)
    (OUT / "targets.json").write_text(json.dumps(fingerprint(values), indent=2) + "\n")


def approach(game, seed, tic, v, condition):
    if condition != "alternate":
        return fork(game, seed, tic, v)
    start(game, seed)
    game.make_action([0], tic - 16)
    for a, n in [(7, 5), (-6, 3), (-6, 3), (-3, 1)]:
        game.make_action([a * v], n)
    frames = [rgb(game)]
    for a in (-3, -11):
        game.make_action([a * v], 2)
        frames.append(rgb(game))
    if hurt(game) or game.get_episode_time() != tic + 1:
        raise RuntimeError("Invalid alternate approach")
    return np.stack(frames).reshape(3, -1)


def sample(game, seed, condition, speed, v, hit, threat):
    tic = hit - 7
    r = {"seed": seed, "condition": condition, "speed": speed, "v": v, "hit": hit}
    future = []
    for side, action in [("left", -24), ("right", 24)]:
        x = approach(game, seed, tic, v, condition)
        state = physics(game, 7, v, threat)
        if side == "left":
            history = x
            r.update(state)
        elif not np.array_equal(history, x) or any(
            r[k] != val for k, val in state.items()
        ):
            raise RuntimeError("Replay drift")
        game.make_action([action], HORIZON)
        live = not game.is_player_dead()
        r[side + "_frame"] = int(live)
        future.append(rgb(game).reshape(-1) if live else np.zeros_like(x[0]))
        if live:
            game.make_action([action], 42 - HORIZON)
        r[side] = int(not game.is_player_dead())
        if r[side] and game.get_episode_time() != tic + 43:
            raise RuntimeError("Wrong survival horizon")
    return r, history, np.stack(future)


def configurations():
    for speed in (7, 10, 16):
        yield "fit", speed, FIT, FIT_V
    for condition, speed in CHECKS.items():
        yield condition, speed, TEST, VELOCITIES


def batch(job):
    condition, speed, seeds, vs = job
    out = []
    with arena("original", inspect=True, speed=speed, analog=True) as game:
        for seed in seeds:
            hit, threat = reference(game, seed, speed)
            for v in vs:
                try:
                    out.append(sample(game, seed, condition, speed, v, hit, threat))
                except Exception as e:
                    raise RuntimeError(f"{seed=} {condition=} {speed=} {v=}") from e
    return out


def main():
    jobs = [
        (key, speed, seeds[i : i + 16], vs)
        for key, speed, seeds, vs in configurations()
        for i in range(0, len(seeds), 16)
    ]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for i, part in enumerate(pool.map(batch, jobs)):
            rows.extend(part)
            if (i + 1) % 10 == 0:
                print(len(rows), "forks", flush=True)
    original = set(Path("transfer/train_histories.txt").read_text().splitlines())
    seen = set()
    for r, x, _ in rows:
        token = hashlib.sha256(x.tobytes()).hexdigest()
        r["train_match"] = int(token in original)
        if r["condition"] == "fit":
            seen.add(token)
        r["fit_match"] = int(token in seen)
    np.savez_compressed(
        OUT / "views.npz",
        x=np.stack([x for _, x, _ in rows]),
        future=np.stack([y for _, _, y in rows]),
    )
    write(OUT / "forks.csv", [r for r, _, _ in rows])
    print(len(rows), "done", flush=True)


if __name__ == "__main__":
    main()
