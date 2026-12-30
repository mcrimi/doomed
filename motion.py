"""Controlled velocity at a common decision point. No neural fitting or state inputs."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import vizdoom as vzd

from collect import start
from dataset import rgb
from rooms import arena

SPEEDS = (7, 9, 10, 13, 16)
VELOCITIES = range(-4, 5)
SEEDS = range(2304, 2644)
DECISIONS = range(2304, 2464)
PROBE_FIT = range(2464, 2564)
PROBE_TEST = range(2564, 2644)
HISTORY = Path("velocity/views.npz")
GV = vzd.GameVariable


def hurt(game):
    return game.is_player_dead() or game.get_game_variable(GV.HEALTH) < 100


def projectiles(game):
    return np.array(
        [
            (o.position_x, o.position_y, o.velocity_x, o.velocity_y)
            for o in game.get_state().objects
            if o.name in ("DoomImpBall", "FasterBall") and o.velocity_x < -1
        ],
        dtype=float,
    ).reshape(-1, 4)


def reference(game, seed, speed):
    start(game, seed)
    game.make_action([0], 40)
    for tic in range(41, 1051):
        previous = projectiles(game)
        game.make_action([0])
        if hurt(game):
            if not len(previous):
                raise RuntimeError(f"No reference threat {seed=} {speed=} {tic=}")
            distances = np.linalg.norm(
                previous[:, :2] + previous[:, 2:] - [-416, 384], axis=1
            )
            threat = previous[distances.argmin()]
            if abs(np.linalg.norm(threat[2:]) - speed) > 0.001 or distances.min() > 40:
                raise RuntimeError(f"Invalid threat {seed=} {speed=} {tic=} {threat=}")
            return tic, threat
    raise RuntimeError("No stationary damage within cap")


def fork(game, seed, tic, v):
    start(game, seed)
    game.make_action([0], tic - 12)
    # Positive analog commands move right (negative y). Preserve the final four
    # tics of visual history, sampling three frames as in the original study.
    game.make_action([8 * v], 4)
    game.make_action([-5 * v], 3)
    game.make_action([-11 * v], 1)
    history = [rgb(game)]
    game.make_action([-11 * v], 2)
    history.append(rgb(game))
    game.make_action([-11 * v])
    game.make_action([-5 * v])
    if hurt(game) or game.get_episode_time() != tic + 1:
        raise RuntimeError(f"Unusable prefix {seed=} {tic=} {v=}")
    history.append(rgb(game))
    return np.stack(history).reshape(3, 3600)


def physics(game, lead, v, threat):
    x, y, vx, vy = [
        game.get_game_variable(k)
        for k in (GV.POSITION_X, GV.POSITION_Y, GV.VELOCITY_X, GV.VELOCITY_Y)
    ]
    if (
        abs(x + 416) > 0.01
        or abs(y - 384) > 0.01
        or abs(vx) > 0.001
        or abs(vy - v) > 0.001
    ):
        raise ValueError(f"Player missed target {x=} {y=} {vx=} {vy=} {v=}")
    # Object indices need not persist across engine resets. Back-project the
    # stationary reference, then check both position and velocity at the fork.
    balls = projectiles(game)
    expected = threat.copy()
    expected[:2] -= (lead - 1) * expected[2:]
    if not len(balls) or np.min(np.max(abs(balls - expected), axis=1)) > 0.01:
        raise RuntimeError(f"Reference shot changed {lead=} {v=} {expected=} {balls=}")
    ball = balls[np.linalg.norm(balls - expected, axis=1).argmin()]
    return {
        "y": y,
        "vy": vy,
        "shot_x": ball[0],
        "shot_y": ball[1],
        "rel_x": ball[2] - vx,
        "rel_y": ball[3] - vy,
    }


def measure(game, seed, speed, v, lead, hit, threat, known):
    tic = hit - lead
    context = fork(game, seed, tic, v)
    record = {
        "seed": seed,
        "speed": speed,
        "v": v,
        "lead": lead,
        "hit": hit,
        **physics(game, lead, v, threat),
        "overlap": int(hashlib.sha256(context.tobytes()).hexdigest() in known),
    }
    if seed in DECISIONS:
        for key, button in [("left", -24), ("right", 24)]:
            if key == "right" and not np.array_equal(context, fork(game, seed, tic, v)):
                raise ValueError("Replay drift")
            game.make_action([button], 42)
            record[key] = int(not game.is_player_dead())
    else:
        record["ttc"] = None
        for t in range(1, 21):
            game.make_action([0])
            if hurt(game):
                record["ttc"] = t
                break
    return record, context


def batch(job):
    speed, seeds = job
    known = set(Path("transfer/train_histories.txt").read_text().splitlines())
    rows = []
    with arena("original", inspect=True, speed=speed, analog=True) as game:
        for seed in seeds:
            hit, threat = reference(game, seed, speed)
            lead = 7 if seed in DECISIONS else 4 + 2 * ((seed - 2464) % 5)
            for v in VELOCITIES:
                try:
                    rows.append(measure(game, seed, speed, v, lead, hit, threat, known))
                except Exception as error:
                    raise RuntimeError(f"Failed {speed=} {seed=} {v=}") from error
    return rows


def write(path, rows):
    with Path(path).open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    jobs = [
        (speed, SEEDS[i : i + 34]) for i in range(0, len(SEEDS), 34) for speed in SPEEDS
    ]
    all_rows = []
    with ProcessPoolExecutor(4) as pool:
        for i, rows in enumerate(pool.map(batch, jobs)):
            all_rows.extend(rows)
            if (i + 1) % 5 == 0:
                print(len(all_rows), "contexts checked", flush=True)
    all_rows.sort(key=lambda r: (r[0]["seed"], r[0]["speed"], r[0]["v"]))
    np.savez_compressed(HISTORY, frames=np.stack([r[1] for r in all_rows]))
    write("velocity/forks.csv", [r for r, _ in all_rows if r["seed"] in DECISIONS])
    write(
        "velocity/targets.csv", [r for r, _ in all_rows if r["seed"] not in DECISIONS]
    )


if __name__ == "__main__":
    main()
