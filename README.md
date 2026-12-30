# DOOMED

**Can a world model tell you which way to dodge?**

I gave a player in ViZDoom one chance to move. Then I replayed the fight from the same seed and tried the other direction.

**Move the walls and the direction rule mostly holds. Speed up the shots by 30% and it falls to chance.** For moving players, the single-frame rule and Action JEPA each picked the only escape in 47 of 94 decisive fights at the alarm. Both still improved survival over doing nothing. [Read the frozen-model experiment](docs/transfer.md).

[Download the experiment](https://github.com/mcrimi/doomed/archive/refs/heads/main.zip) and open **doomed.html**. The interactive report runs offline. It includes the original timing puzzle, all 512 direction tests, the follow-up with no countdown, and an interactive comparison of four room and projectile conditions.

[![Interactive report, showing the nine-tic timing trap](docs/cover.png)](doomed.html)

## The lab notebook

| Experiment | What we learned | Evidence |
|---|---|---|
| [00 · Last Tic](PILOT.md) | Starting sooner can get you killed. In seed 122, left worked ten and eight tics early. Nine failed. | [17,920 forks](branches.csv) · [pilot explorer](index.html) |
| [01 · Imagined futures](docs/experiment-01.md) | A model can match an action's visual effect to the right scene and still choose the losing move. Increasing the weight on the difference between futures showed no clear gain. | [Results and case scores](results.json) · [overlap audit](audit.py) |
| [02 · One intervention](docs/override.md) | A shared alarm trained on stationary players also helped moving players. The simple baseline remains hard to beat. | [Plan recorded in advance](https://github.com/mcrimi/doomed/blob/800c3c7/docs/override.md) · [512 runs](override.csv) |
| [03 · Move the walls, speed up the shots](docs/transfer.md) | With Action JEPA, 218 of 256 moving players survived in the original room, 200 in the taper, 160 with faster shots and 140 with both changes. | [4,096 decisions](transfer/trials.csv) · [Paired estimates](transfer/summary.json) |
| [04 · One tic later](docs/moonshot.md) · proposed | Always guessing that one extra tic changes nothing gets 94.1% accuracy and misses every change in the pilot. Can a model locate those changes? | [Derivation and proposed test](docs/moonshot.md) |

[Snakeformer](https://github.com/mcrimi/snakeformer) taught me that a model can get almost every frame right and still break the game. Here I want to know which mistakes change a decision. The player faces two layouts of one [ViZDoom](https://vizdoom.farama.org/) scenario and has two actions. The experiment tests compact predictors trained from scratch. It says little about larger models or other maps.

## Reproduce

Tested on Linux, Python 3.12 and CPU PyTorch. No commercial game files, credentials, GPU or paid endpoints are needed. The engine uses the included Take Cover scenario. Raw frames, training checkpoints and the virtual environment stay local. Experiment 03 includes a frozen inference snapshot so you can reproduce the transfer test without training.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ml.txt
python -m unittest -v

# Experiment 03 only. No training required.
python shift.py       # fixed snapshot, 4 conditions and two protocols
python shift_stats.py # recompute paired comparisons from the CSV
python report.py      # rebuild the interactive reader

# Optional, to reproduce the earlier training experiments from scratch.
python dataset.py     # 1,024 training cases and two tests of 256 cases
python models.py      # 4 predictors × 3 initializations
python score.py       # frozen readouts, bootstrap intervals and results.json
python audit.py       # exact history matches across splits
python override.py    # 512 new episodes without the countdown
python report.py      # regenerate doomed.html from recorded outcomes
```

For the original pilot, follow [the separate instructions](PILOT.md). Running the commands replaces the corresponding outputs. To rebuild just the interactive report, use Python's standard library and the committed measurements with `python report.py`.

## Keeping this useful

Each new run gets a [numbered note](docs/template.md). Commit the question, comparison, sample and stopping rule before evaluating on fresh seeds. Append what failed and what changed, link the raw outcomes and add a row above. Keep all branches from a seed in one split. Seeds 0–2303 have been used. Start new held-out work at 2304 or later and check for matching histories.

The next control is to vary intervention timing while keeping the maneuver and endpoint fixed. That can tell us how much the alarm costs when projectiles move faster.
