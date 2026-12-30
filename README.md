# DOOMED

**Can a world model tell you which way to dodge?**

I gave a player in ViZDoom one chance to move. Then I replayed the fight from the same seed and tried the other direction.

With the player already moving, **93 of 256** made it through five seconds without help. A learned alarm and an action-conditioned JEPA brought that to **212**. The same alarm and a linear rule looking at one screenshot got **216**. Four lives separate them. On this sample the difference is small enough to go either way.

[Download the experiment](https://github.com/mcrimi/doomed/archive/refs/heads/main.zip) and open **doomed.html**. The interactive report runs offline. It includes the original timing puzzle, all 512 direction tests and the follow-up with no countdown.

[![Interactive report, showing the nine-tic timing trap](docs/cover.png)](doomed.html)

## The lab notebook

| Experiment | What we learned | Evidence |
|---|---|---|
| [00 · Last Tic](PILOT.md) | Starting sooner can get you killed. In seed 122, left worked ten and eight tics early. Nine failed. | [17,920 forks](branches.csv) · [pilot explorer](index.html) |
| [01 · Imagined futures](docs/experiment-01.md) | A model can match an action's visual effect to the right scene and still choose the losing move. Increasing the weight on the difference between futures showed no clear gain. | [Results and case scores](results.json) · [overlap audit](audit.py) |
| [02 · One intervention](docs/override.md) | A shared alarm trained on stationary players also helped moving players. The simple baseline remains hard to beat. | [Plan recorded in advance](https://github.com/mcrimi/doomed/blob/800c3c7/docs/override.md) · [512 runs](override.csv) |
| [03 · One tic later](docs/moonshot.md) · proposed | Always guessing that one extra tic changes nothing gets 94.1% accuracy and misses every change in the pilot. Can a model locate those changes? | [Derivation and proposed test](docs/moonshot.md) |

[Snakeformer](https://github.com/mcrimi/snakeformer) taught me that a model can get almost every frame right and still break the game. Here I want to know which mistakes change a decision. The player sees one [ViZDoom](https://vizdoom.farama.org/) room and has two actions. The experiment tests compact predictors trained from scratch. It says little about larger models or other maps.

## Reproduce

Tested on Linux, Python 3.12 and CPU PyTorch. No commercial game files, credentials, GPU or paid endpoints are needed. The engine uses the included Take Cover scenario. Raw frames, the virtual environment and trained weights stay local.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ml.txt
python -m unittest -v

python dataset.py     # 1,024 training cases and two tests of 256 cases
python models.py      # 4 predictors × 3 initializations
python score.py       # frozen readouts, bootstrap intervals and results.json
python audit.py       # exact history matches across splits
python override.py    # 512 new episodes without the countdown
python report.py      # regenerate doomed.html from recorded outcomes
```

For the original pilot, follow [the separate instructions](PILOT.md). Running the commands replaces the corresponding outputs. To rebuild just the interactive report, use Python's standard library and the committed measurements with `python report.py`.

## Keeping this useful

Each new run gets a [numbered note](docs/template.md). Commit the question, comparison, sample and stopping rule before evaluating on fresh seeds. Append what failed and what changed, link the raw outcomes and add a row above. Keep all branches from a seed in one split. Seeds 0–2047 have been used. Start new held-out work at 2048 or later and check for matching histories.

The next two controls I want are mirrored training examples with left and right swapped, and a test on a second map. Both ask whether the simple model's advantage depends on the symmetry of this room.
