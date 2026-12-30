# DOOMED

**Can a world model tell you which way to dodge?**

I gave a player in ViZDoom one chance to move. Then I replayed the fight from the same seed and tried the other direction.

**The velocity was readable. The dodge was wrong.** In 426 matched pairs, reversing player momentum reversed the only move that saved the player. Action JEPA got both moves right in just **one pair**. A linear probe on its frozen history could recover the direction in all 426. A probe on a random encoder could too. [Read Experiment 04](docs/velocity.md).

[Download the experiment](https://github.com/mcrimi/doomed/archive/refs/heads/main.zip) and open **doomed.html**. Choose **Motion** to explore the heatmap. Switch between correct dodges and survival, select a cell for exact counts, then compare probes on familiar and held-out projectile speeds. The report works offline.

[![Action JEPA picks the right direction from rest and struggles at high lateral velocities](docs/velocity.png)](docs/velocity.md)

## The lab notebook

| Experiment | What we learned | Evidence |
|---|---|---|
| [00 · Last Tic](PILOT.md) | Starting sooner can get you killed. In seed 122, left worked ten and eight tics early. Nine failed. | [17,920 forks](branches.csv) · [pilot explorer](index.html) |
| [01 · Imagined futures](docs/experiment-01.md) | A model can match an action's visual effect to the right scene and still choose the losing move. Increasing the weight on the difference between futures showed no clear gain. | [Results and case scores](results.json) · [overlap audit](audit.py) |
| [02 · One intervention](docs/override.md) | A shared alarm trained on stationary players also helped moving players. The simple baseline remains hard to beat. | [Plan recorded in advance](https://github.com/mcrimi/doomed/blob/800c3c7/docs/override.md) · [512 runs](override.csv) |
| [03 · Move the walls, speed up the shots](docs/transfer.md) | With Action JEPA, 218 of 256 moving players survived in the original room, 200 in the taper, 160 with faster shots and 140 with both changes. | [4,096 decisions](transfer/trials.csv) · [Paired estimates](transfer/summary.json) |
| [04 · Same spot, different momentum](docs/velocity.md) | At training shot speed, Action JEPA chose correctly in 52/52 decisive cases from rest and 71/179 at the highest player speeds. The probes could read relative lateral velocity far better than forward velocity on held-out speeds. | [7,200 decisions](velocity/choices.csv) · [Heatmap](velocity/heatmap.csv) · [Frozen probes](velocity/probes.csv) |
| [05 · One tic later](docs/moonshot.md) · proposed | Always guessing that one extra tic changes nothing gets 94.1% accuracy and misses every change in the pilot. Can a model locate those changes? | [Derivation and proposed test](docs/moonshot.md) |

[Snakeformer](https://github.com/mcrimi/snakeformer) taught me that a model can get almost every frame right and still break the game. Here I want to know which mistakes change a decision. The player faces two layouts of one [ViZDoom](https://vizdoom.farama.org/) scenario and has two actions. The experiment tests compact predictors trained from scratch. It says little about larger models or other maps.

## Reproduce

Tested on Linux, Python 3.12 and CPU PyTorch. No commercial game files, credentials, GPU or paid endpoints are needed. The engine uses the included Take Cover scenario. Raw frames, training checkpoints and the virtual environment stay local. Experiment 03 includes a frozen inference snapshot so you can run Experiments 03 and 04 without retraining the controllers.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ml.txt
python -m unittest -v

# Experiment 04. Only the diagnostic regressions are fitted.
python motion.py         # collect the 45 conditions in ViZDoom
python motion_scores.py  # frozen decisions, heatmaps and paired comparisons
python motion_probes.py  # probe fits, controls and held-out predictions
python motion_readout.py # exploratory test on matched decisions
python report.py         # rebuild the offline report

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

Each new run gets a [numbered note](docs/template.md). Commit the question, comparison, sample and stopping rule before evaluating on fresh seeds. Append what failed and what changed, link the raw outcomes and add a row above. Keep all branches from a seed in one split. Seeds 0–2643 have been used. Start new held-out work at 2644 or later and check for matching histories.

The next control I’d run is to reach the same position and velocity with a different acceleration history. If the probe still works, that weakens the explanation that it recognized our particular maneuver.
