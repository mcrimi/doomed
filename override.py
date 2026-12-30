"""Prospective, one-shot interventions. See docs/override.md for the locked protocol."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("ALSOFT_DRIVERS", "null")
import csv
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import torch
import vizdoom as vzd

import collect
from dataset import rgb
from metrics import paired_mean
from models import KINDS, REPEATS, Predictor, load_data
from probe import prefix
from score import baseline, ridge

END = 175
SEEDS = range(1792, 2048)


def train_alarm(game, data):
    # Reuse the positive training frames. Replay earlier frames for negatives.
    negatives = []
    for i in range(512):
        prefix(game, int(data["seed"][i]), False, int(data["death"][i]) - 28)
        negatives.append(rgb(game).flatten())
    positive = (data["x"][:512, -1] + data["mean"]).numpy()
    x = np.concatenate([positive, np.asarray(negatives) / 4080])
    mean = x.mean(0)
    w = ridge(x - mean, np.repeat([0.5, -0.5], 512))
    return mean, w


def action(seed, moving, t):
    return (
        [collect.LEFT, collect.RIGHT][(seed + t // 12) % 2] if moving else collect.IDLE
    )


def play(game, seed, moving, alarm):
    mean, w = alarm
    collect.start(game, seed)
    ring = deque(maxlen=5)
    when = None
    context = None
    for t in range(END):
        if when is None:
            ring.append(rgb(game).flatten() / 4080)
            if len(ring) == 5 and (ring[-1] - mean) @ w >= 0:
                when = t
                context = np.stack([ring[0], ring[2], ring[4]])
        collect.until(game, action(seed, moving, t), 1)
        if game.is_player_dead():
            break
    base = int(not game.is_player_dead())
    if when is None:
        return base, None, [base, base], None
    y = []
    for move in [collect.LEFT, collect.RIGHT]:
        prefix(game, seed, moving, when)
        if not np.array_equal(rgb(game).flatten() / 4080, context[-1]):
            raise ValueError("prefix drift")
        collect.until(game, move, min(35, END - when))
        for t in range(when + 35, END):
            if game.is_player_dead():
                break
            collect.until(game, action(seed, moving, t), 1)
        y.append(int(not game.is_player_dead()))
    return base, when, y, context


@torch.no_grad()
def decisions(data, x):
    # Refit only the identical two deterministic baselines using the training split.
    n = data["n"]
    supplied = {**data, "x": torch.cat((data["x"][:n], x))}
    choices = {k: baseline(supplied, k == "direct")[n:] for k in ("ridge", "direct")}
    for k in KINDS:
        scores = []
        for seed in REPEATS:
            path = Path("weights") / f"{k}-{seed}"
            net = Predictor(k).eval()
            state = torch.load(
                path.with_suffix(".pt"), weights_only=True, map_location="cpu"
            )
            net.load_state_dict(state["model"])
            pred = net(x)[0].numpy()
            with np.load(f"{path}-probe.npz") as probe:
                scores.append((pred - probe["mu"]) @ probe["w"] + probe["bias"])
        choices[k] = np.mean(scores, axis=0)
    return choices


def summarize(rows):
    for moving in [False, True]:
        group = [r for r in rows if r["moving"] == moving]
        before = np.array([r["base"] for r in group])
        y = np.array([[r["left"], r["right"]] for r in group])
        print(
            "moving" if moving else "idle",
            "base",
            before.sum(),
            "alarms",
            sum(r["tic"] is not None for r in group),
            "best at alarm",
            y.max(1).sum(),
        )
        for name in ["ridge", "direct", *KINDS]:
            r = np.array([row[name] for row in group])
            net = r - before
            _, interval = paired_mean([row["seed"] for row in group], net)
            print(
                name,
                "survivors",
                r.sum(),
                "rescues",
                net.clip(min=0).sum(),
                "harms",
                (-net).clip(min=0).sum(),
                "95% CI",
                interval,
            )


def main():
    torch.set_num_threads(2)
    data = load_data()
    root = Path.cwd()
    rows = []
    views = []
    with tempfile.TemporaryDirectory(dir=root) as temp:
        os.chdir(temp)
        game = vzd.DoomGame()
        try:
            game.load_config(str(Path(vzd.scenarios_path) / "take_cover.cfg"))
            game.set_window_visible(False)
            game.set_sound_enabled(False)
            game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
            game.init()
            alarm = train_alarm(game, data)
            for moving in (False, True):
                for seed in SEEDS:
                    base, tic, y, view = play(game, seed, moving, alarm)
                    rows.append(
                        {
                            "seed": seed,
                            "moving": moving,
                            "tic": tic,
                            "base": base,
                            "left": y[0],
                            "right": y[1],
                        }
                    )
                    views.append(np.zeros((3, 3600)) if view is None else view)
        finally:
            game.close()
            os.chdir(root)
    x = torch.tensor(np.stack(views), dtype=torch.float32) - data["mean"]
    for name, scores in decisions(data, x).items():
        for row, (left, right) in zip(rows, scores):
            row[name] = (
                row["left"]
                if left > right
                else row["right"]
                if right > left
                else (row["left"] + row["right"]) / 2
            )
    with open("override.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)


if __name__ == "__main__":
    main()
