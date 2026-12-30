"""Fork real ViZDoom episodes by replaying a seeded input prefix."""

import argparse
import csv
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("ALSOFT_DRIVERS", "null")
import numpy as np
import vizdoom as vzd

IDLE, LEFT, RIGHT = [0, 0], [1, 0], [0, 1]
TPS = 35
CAP = 1050


def start(game, seed):
    game.set_seed(seed)
    game.new_episode()
    if game.get_episode_time() != 1:
        raise RuntimeError("Unexpected scenario start")


def until(game, action, ticks):
    if ticks > 0:
        game.make_action(action, ticks)
    return game.get_episode_time() - 1


def snapshot(game):
    state = game.get_state()
    return state.screen_buffer.copy(), state.game_variables.copy()


def episode(game, seed):
    start(game, seed)
    death = until(game, IDLE, CAP)
    if not game.is_player_dead() or death <= TPS:
        raise RuntimeError(f"No suitable death for seed {seed} within {CAP} tics")

    # Collect the factual observations. Reproduce them at every intervention.
    start(game, seed)
    until(game, IDLE, death - TPS)
    history = {}
    for lead in range(TPS, 0, -1):
        history[lead] = snapshot(game)
        t = until(game, IDLE, 1)
    if t != death or not game.is_player_dead():
        raise RuntimeError(f"Inconsistent death for {seed}")

    rows = []
    for lead, (frame, variables) in history.items():
        for direction, action in [("L", LEFT), ("R", RIGHT)]:
            start(game, seed)
            t = until(game, IDLE, death - lead)
            img, obs = snapshot(game)
            if (
                t != death - lead
                or not np.array_equal(img, frame)
                or not np.array_equal(obs, variables)
            ):
                raise RuntimeError(f"Prefix mismatch at {seed}, {lead}, {direction}")
            end = until(game, action, lead + TPS)
            died = game.is_player_dead()
            if not died and end != death + TPS:
                raise RuntimeError("Truncated branch")
            rows.append(
                {
                    "seed": seed,
                    "death": death,
                    "lead": lead,
                    "direction": direction,
                    "branch_death": end if died else "",
                    "hp_at_fork": int(obs[0]),
                }
            )
    return rows


def batch(seeds):
    original = Path.cwd()
    with tempfile.TemporaryDirectory(dir=original) as work:
        os.chdir(work)
        game = vzd.DoomGame()
        try:
            game.load_config(str(Path(vzd.scenarios_path) / "take_cover.cfg"))
            game.set_window_visible(False)
            game.set_sound_enabled(False)
            game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
            game.init()
            return [row for seed in seeds for row in episode(game, seed)]
        finally:
            game.close()
            os.chdir(original)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("branches.csv"))
    args = parser.parse_args()
    if min(args.workers, args.episodes) < 1:
        parser.error("Use positive episode and worker counts")
    with ProcessPoolExecutor(args.workers) as pool:
        batches = pool.map(
            batch, [range(i, args.episodes, args.workers) for i in range(args.workers)]
        )
        rows = sorted(
            (r for b in batches for r in b),
            key=lambda r: (r["seed"], r["lead"], r["direction"]),
        )
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows):,} verified forks from {args.episodes} seeds")


if __name__ == "__main__":
    main()
