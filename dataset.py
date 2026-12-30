"""Matched forks from Take Cover. The simulator supplies training views and labels separately."""

import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import vizdoom as vzd

import collect
from probe import LEAD, prefix

TRAIN = range(512, 1536)
TEST = range(1536, 1792)
HORIZON = 4


def rgb(game):
    return (
        game.get_state()
        .screen_buffer.reshape(3, 30, 4, 40, 4)
        .sum(axis=(2, 4), dtype=np.uint16)
    )


def example(game, seed, moving):
    death = prefix(game, seed, moving, collect.CAP)
    if death < LEAD + 5 or not game.is_player_dead():
        raise ValueError(f"Invalid original episode {seed}")
    fork = death - LEAD
    futures, y, valid = [], [], []
    for direction, action in enumerate([collect.LEFT, collect.RIGHT]):
        # Capture three observations while maintaining the exact 12-tic policy phase.
        if prefix(game, seed, moving, fork - 4) != fork - 4:
            raise ValueError("prefix ended early")
        history = [rgb(game)]
        for t in range(fork - 4, fork):
            past = (
                [collect.LEFT, collect.RIGHT][(seed + t // 12) % 2]
                if moving
                else collect.IDLE
            )
            collect.until(game, past, 1)
            if (fork - t) % 2:
                history.append(rgb(game))
        if direction == 0:
            context = np.stack(history)
        elif not np.array_equal(context, history):
            raise ValueError("prefix drift")
        collect.until(game, action, HORIZON)
        live = not game.is_player_dead()
        valid.append(live)
        # No terminal padding for the representation loss. Exclude such pairs
        # from fitting the dynamics and retrieval only; retain all decisions.
        futures.append(rgb(game) if live else np.zeros_like(history[0]))
        if live:
            end = collect.until(game, action, LEAD + 35 - HORIZON)
            if not game.is_player_dead() and end != death + 35:
                raise ValueError("unexpected horizon")
        y.append(int(not game.is_player_dead()))
    return seed, moving, death, context, futures, y, all(valid)


def batch(jobs):
    root = Path.cwd()
    with tempfile.TemporaryDirectory(dir=root) as path:
        os.chdir(path)
        game = vzd.DoomGame()
        try:
            game.load_config(str(Path(vzd.scenarios_path) / "take_cover.cfg"))
            game.set_window_visible(False)
            game.set_sound_enabled(False)
            game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
            game.init()
            return [example(game, *job) for job in jobs]
        finally:
            game.close()
            os.chdir(root)


if __name__ == "__main__":
    jobs = [(i, False) for i in TRAIN] + [(i, m) for m in (False, True) for i in TEST]
    with ProcessPoolExecutor(3) as pool:
        rows = sorted(
            [
                r
                for chunk in pool.map(batch, [jobs[i::3] for i in range(3)])
                for r in chunk
            ],
            key=lambda r: (r[1], r[0]),
        )
    data = dict(
        zip(
            ["seed", "moving", "death", "context", "future", "y", "valid"],
            map(np.array, zip(*rows)),
        )
    )
    print("Cases", len(rows), "complete pairs", data["valid"].sum())
    np.savez_compressed("forks.npz", **data)
