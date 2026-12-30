"""A deliberately simple, screen-only baseline at seven tics before death."""

import os
import tempfile
from pathlib import Path

import numpy as np
import vizdoom as vzd

import collect
from analyze import read

LEAD = 7
SPLIT = 192


def prefix(game, seed, moving, ticks):
    collect.start(game, seed)
    if not moving:
        return collect.until(game, collect.IDLE, ticks)
    for block, start in enumerate(range(0, ticks, 12)):
        t = collect.until(
            game,
            [collect.LEFT, collect.RIGHT][(seed + block) % 2],
            min(12, ticks - start),
        )
        if game.is_player_dead():
            return t
    return ticks


def transfer(game, dual, train):
    rows = []
    for moving in (False, True):
        for seed in range(256, 512):
            death = prefix(game, seed, moving, collect.CAP)
            assert game.is_player_dead() and death > LEAD
            outcomes = []
            for action in [collect.LEFT, collect.RIGHT]:
                fork = prefix(game, seed, moving, death - LEAD)
                assert fork == death - LEAD
                frame = game.get_state().screen_buffer.copy()
                if not outcomes:
                    first = frame
                else:
                    assert np.array_equal(first, frame)
                end = collect.until(game, action, LEAD + 35)
                assert end == death + 35 or game.is_player_dead()
                outcomes.append(int(not game.is_player_dead()))
            choose = int(encode(first) @ train.T @ dual > 0)
            rows.append(
                {
                    "policy": "moving" if moving else "idle",
                    "seed": seed,
                    "death": death,
                    "L": outcomes[0],
                    "R": outcomes[1],
                    "choice": "LR"[choose],
                }
            )
        group = rows[-256:]
        decisive = [r for r in group if r["L"] != r["R"]]
        print(
            group[0]["policy"],
            "L, R, ridge, oracle",
            sum(r["L"] for r in group),
            sum(r["R"] for r in group),
            sum(r[r["choice"]] for r in group),
            sum(max(r["L"], r["R"]) for r in group),
            "correct when decisive",
            sum(r[r["choice"]] for r in decisive),
            "of",
            len(decisive),
        )
    return rows


def encode(image):
    pooled = image.astype(float).reshape(3, 30, 4, 40, 4).mean(axis=(2, 4)) / 255
    return (pooled[:, :, :20] - pooled[:, :, ::-1][:, :, :20]).ravel()


def evaluate(game, data):
    features, outcomes = [], []
    for seed, case in sorted(data.items()):
        collect.start(game, seed)
        collect.until(game, collect.IDLE, case["death"] - LEAD)
        image = game.get_state().screen_buffer
        # Pool RGB pixels to 40 x 30 and keep the difference across the midline.
        features.append(encode(image))
        outcomes.append([case[d][LEAD - 1] == 36 for d in "LR"])

    x, y = np.array(features), np.array(outcomes, dtype=int)
    # Fit ridge regression to (right survival - left survival), no intercept.
    train = x[:SPLIT]
    dual = np.linalg.solve(train @ train.T + np.eye(SPLIT), (y[:, 1] - y[:, 0])[:SPLIT])
    choice = (x[SPLIT:] @ train.T @ dual > 0).astype(int)
    test = y[SPLIT:]
    print(f"{len(test)} held-out seeds, {LEAD} tics before death")
    print("always L, always R", test.sum(axis=0), "random expected", test.sum() / 2)
    print(
        "ridge",
        test[np.arange(len(test)), choice].sum(),
        "oracle",
        test.max(axis=1).sum(),
    )
    decisive = test.sum(axis=1) == 1
    print(
        "correct when exactly one direction works",
        test[np.arange(len(test)), choice][decisive].sum(),
        "of",
        decisive.sum(),
    )

    return transfer(game, dual, train)


def verify(game, data):
    for seed in [122, 160]:
        case = data[seed]
        death = case["death"]
        for action in [collect.IDLE, collect.LEFT, collect.RIGHT]:
            for lead in range(1, 36):
                collect.start(game, seed)
                for tic in range(1, death + 36):
                    game.make_action(collect.IDLE if tic <= death - lead else action, 1)
                    if game.is_player_dead():
                        break
                actual = tic - death if game.is_player_dead() else 36
                expected = (
                    0
                    if action == collect.IDLE
                    else case["L" if action == collect.LEFT else "R"][lead - 1]
                )
                assert actual == expected, (seed, lead, action, actual, expected)
        print(f"Verified seed {seed} one tic at a time")


if __name__ == "__main__":
    data = read()
    assert set(data) == set(range(256))
    root = Path.cwd()
    with tempfile.TemporaryDirectory(dir=root) as work:
        os.chdir(work)
        game = vzd.DoomGame()
        try:
            game.load_config(str(Path(vzd.scenarios_path) / "take_cover.cfg"))
            game.set_window_visible(False)
            game.set_sound_enabled(False)
            game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
            game.init()
            verify(game, data)
            rows = evaluate(game, data)
        finally:
            game.close()
            os.chdir(root)

    import csv

    with open("transfer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
