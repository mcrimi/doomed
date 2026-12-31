"""Matched first moves under prescribed future schedules for experiments 06–08."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dataset import rgb
from motion import fork, physics, reference, write
from rooms import arena

ROOT = Path("plans")
TRAIN = ("H", "W", "R1", "R3", "R5", "R7", "R9")
TEST = ("H", "W", "R2", "R4", "R6", "R8", "B17", "B25", "B48", "B14")
START = {"doom": 3060, "catch": 5460}
NFIT = 1600
NTEST = 800


def codes(key):
    a = np.ones(10, dtype=int)
    if key == "W":
        a[0] = 0
    elif key != "H":
        for t in key[1:]:
            a[int(t) :] *= -1
    return a


def setup(seed, start):
    i = seed - start
    return int(8 + i % 5), (0, -1, 0, 1)[i // 5 % 4], TRAIN if i < NFIT else TEST


def simulate(game, commands, duration):
    # Positive means left. Only the game's analog API uses the opposite sign.
    times = set(np.flatnonzero(np.diff(commands)) + 1) | {4, 8, duration}
    images = np.zeros((2, 3600), dtype=np.uint16)
    available = 0
    prev = 0
    for end in sorted(times):
        game.make_action([-24 * int(commands[prev])], int(end - prev))
        if game.is_player_dead():
            return 0, images, available
        if end in (4, 8):
            images[available] = rgb(game).ravel()
            available += 1
        prev = end
    return 1, images, available


def doom_scene(game, seed, override=None):
    lead, v, menus = setup(seed, START["doom"])
    menus = override or menus
    hit, threat = reference(game, seed, 10)
    rows = []
    images = []
    x = None
    for menu in menus:
        r = {"seed": seed, "lead": lead, "v": v, "menu": menu, "hit": hit}
        for sign, side in [(1, "L"), (-1, "R")]:
            history = fork(game, seed, hit - lead, v)
            state = physics(game, lead, v, threat)
            if x is None:
                x = history
                original = state
            elif not np.array_equal(history, x) or state != original:
                raise ValueError("Branch drift")
            survived, frames, n = simulate(game, sign * codes(menu), lead + 35)
            if survived and game.get_episode_time() != hit + 36:
                raise ValueError("Incorrect endpoint")
            r[side] = survived
            r[side + "_frames"] = n
            images.append(frames)
        rows.append(r)
    return rows, x, np.stack(images).reshape(len(rows), 2, 2, -1)


def batch(seeds):
    with arena("original", inspect=True, analog=True, speed=10) as game:
        out = []
        for seed in seeds:
            try:
                out.append(doom_scene(game, seed))
            except Exception as error:
                raise RuntimeError(f"Failed at {seed}") from error
        return out


def save(domain, scenes):
    rows = []
    fit = set()
    contexts = []
    futures = []
    prev = (
        set(Path("transfer/train_histories.txt").read_text().splitlines())
        if domain == "doom"
        else set()
    )
    for i, (records, x, images) in enumerate(scenes):
        token = hashlib.sha256(x.tobytes()).hexdigest()
        if i < NFIT:
            fit.add(token)
        for r in records:
            r["fit_match"] = int(token in fit)
            r["old_match"] = int(token in prev)
            rows.append(r)
        contexts.append(x)
        futures.append(images)
    np.savez_compressed(
        ROOT / f"{domain}_views.npz",
        history=np.stack(contexts),
        future=np.concatenate(futures),
    )
    write(ROOT / f"{domain}_forks.csv", rows)


def read(domain, kind="forks"):
    with (ROOT / f"{domain}_{kind}.csv").open() as f:
        rows = list(csv.DictReader(f))
    start = START[domain]
    expected = [
        (seed, lead, v, k)
        for seed in range(start, start + NFIT + NTEST)
        for lead, v, menus in [setup(seed, start)]
        for k in menus
        if kind == "forks" or seed >= start + NFIT
    ]
    if [
        (int(r["seed"]), int(r["lead"]), int(r["v"]), r["menu"]) for r in rows
    ] != expected:
        raise ValueError("Grid drift")
    return rows


def main():
    seeds = range(START["doom"], START["doom"] + NFIT + NTEST)

    def stream(pool):
        for i, part in enumerate(
            pool.map(batch, [seeds[j : j + 20] for j in range(0, len(seeds), 20)])
        ):
            yield from part
            if (i + 1) % 10 == 0:
                print((i + 1) * 20, "seeds replayed", flush=True)

    with ProcessPoolExecutor(4) as pool:
        save("doom", stream(pool))
    print("Verified rows", len(read("doom")))


if __name__ == "__main__":
    main()
