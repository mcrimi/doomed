# DOOMED

**Can you outdodge a world model?**

[Download the game](https://github.com/mcrimi/doomed/raw/refs/heads/main/play.html) · [How to play](play/README.md) · [The research](docs/velocity.md#what-happened)

Open **play.html** in your browser. Choose left or right in eight recorded ViZDoom situations. After each dodge, flip your starting momentum and watch what happens to the safe move and the model’s choice. Switch to **Arcade** to strafe and shoot in real time. Both modes run offline with original pixel art.

[![The playable DOOMED arena with an incoming shot and controls for dodging left or right](docs/play.png)](https://github.com/mcrimi/doomed/raw/refs/heads/main/play.html)

## Can a world model tell you which way to dodge?

I gave a player in ViZDoom one chance to move. Then I replayed the fight from the same seed and tried the other direction.

**Does learning to predict the future help you choose a move?** I trained the same network with and without a forecasting loss. Then I asked it to choose between plans with two turns when it had only seen one. I repeated the experiment in a second simulator where the player has to catch a moving target.

On the full timing grid with expanded training coverage, latent prediction added **0.86 percentage points** in Doom and cost **6.38 points** in Catch. In Doom, changing which four plans were tested could reverse the conclusion. In Catch, direct training won all 58,905 possible selections of four schedules. These are overlapping subsets of one test grid.

[Read the investigation](docs/reversals.md#results) or [download the repo](https://github.com/mcrimi/doomed/archive/refs/heads/main.zip) and open **doomed.html**. Choose **Plans** for the two-task comparison and interactive grid. The report works offline.

[![Change in Catch accuracy from adding a latent prediction loss, for every pair of turn times](docs/reversals.png)](docs/reversals.md#results)

**Does the way we test models matter outside games?** On [two public benchmarks](docs/external.md#results), I compared reusing the same three variants for every example with drawing three afresh each time. On corrupted digits, the error in estimated accuracy gaps fell by 97%, yet every fixed panel already picked the right winners. On multilingual inference, the reduction missed our threshold and the closest comparison produced more mistaken ties. The two-task test failed.

## The lab notebook

| Experiment | What we learned | Evidence |
|---|---|---|
| [00 · Last Tic](PILOT.md) | Starting sooner can get you killed. In seed 122, left worked ten and eight tics early. Nine failed. | [17,920 forks](branches.csv) · [pilot explorer](index.html) |
| [01 · Imagined futures](docs/experiment-01.md) | A model can match an action's visual effect to the right scene and still choose the losing move. Increasing the weight on the difference between futures showed no clear gain. | [Results and case scores](results.json) · [overlap audit](audit.py) |
| [02 · One intervention](docs/override.md) | A shared alarm trained on stationary players also helped moving players. The simple baseline remains hard to beat. | [Plan recorded in advance](https://github.com/mcrimi/doomed/blob/800c3c7/docs/override.md) · [512 runs](override.csv) |
| [03 · Move the walls, speed up the shots](docs/transfer.md) | With Action JEPA, 218 of 256 moving players survived in the original room, 200 in the taper, 160 with faster shots and 140 with both changes. | [4,096 decisions](transfer/trials.csv) · [Paired estimates](transfer/summary.json) |
| [04 · Same spot, different momentum](docs/velocity.md) | At training shot speed, Action JEPA chose correctly in 52/52 decisive cases from rest and 71/179 at the highest player speeds. The probes could read relative lateral velocity far better than forward velocity on held-out speeds. | [7,200 decisions](velocity/choices.csv) · [Heatmap](velocity/heatmap.csv) · [Frozen probes](velocity/probes.csv) |
| [05 · Where does the dodge break?](docs/decision.md) | The left–right difference still encodes motion. The original scorer uses it poorly, and the predicted change under momentum reversal usually points against the observed change. | [6,912 test decisions](decision/margins.csv) · [Paired comparisons](decision/results.csv) · [Alignment](decision/alignment.csv) |
| [06 · Break the shortcut](docs/plans.md#results) | Waiting one tic changed the set of escapes in 109/800 fights. It never flipped the sole winning side. Matching on velocity, timing and action plan still left 129 opposite-winner pairs across unseen plans. | [Doom forks](plans/doom_forks.csv) · [Timing](plans/doom_timing.csv) |
| [07 · Unseen action sequences](docs/plans.md#results) | On four unseen two-turn schedules, direct training got 227/242 decisive cases right versus 218/242 with a latent forecast loss. | [Test scores](plans/doom_scores.csv) · [Intervals](plans/doom_intervals.csv) |
| [08 · Catch instead of dodge](docs/plans.md#results) | The same comparison in an independent interception task favored direct training by 19.6 points. | [Simulator](plan_catch.py) · [Test scores](plans/catch_scores.csv) |
| [09 · Every two-turn schedule](docs/reversals.md#results) | Catch still showed a penalty across all 36 schedules. Reducing the forecast loss or adding a separate projection recovered most of it. | [Doom](plans/doom_grid_metrics.csv) · [Catch](plans/catch_grid_metrics.csv) · [All four-schedule subsets](plans/panels.csv) |
| [10 · Four trials per scene](docs/sampling.md#results) | Drawing new schedules for each scene cut the wrong-verdict rate from 15.64% to 4.81% versus a fixed stratified panel. Globally balancing the draws missed the adoption bar. | [All eight comparisons](plans/sampling.csv) · [Decision](plans/sampling.json) |
| [11 · Beyond our benchmark](docs/external.md#results) | Varying the test panel cut gap RMSE by 96.96% on MNIST-C and 22.76% on exploratory XNLI. Two XNLI pairs failed label alignment. | [All six comparisons](external/risks.csv) · [Decision](external/summary.json) · [Reproduce](docs/external.md#reproduction) |

[Snakeformer](https://github.com/mcrimi/snakeformer) taught me that a model can get almost every frame right and still break the game. Here I want to know which mistakes change a decision. This repo uses [ViZDoom](https://vizdoom.farama.org/) Take Cover and a small interception simulator. The policies are compact networks trained from scratch. The results concern this training setup and these tasks. Neither agent searches over rollouts at inference.

## Reproduce

Tested on Linux, Python 3.12 and CPU PyTorch. No commercial game files, credentials, GPU or paid endpoints are needed. The engine uses the included Take Cover scenario. Raw frames, training checkpoints and the virtual environment stay local. Experiment 03 includes a frozen inference snapshot so you can run Experiments 03–05 without retraining the controllers.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ml.txt
python -m unittest -v

# Experiments 06–08. Collect and train in two environments.
python plan_data.py
python plan_catch.py
python plan_train.py
python plan_eval.py

# Experiment 10. Standalone audit of committed Experiment 09 results.
python sampling.py

# Experiment 11. Rescore archived model predictions with NumPy.
python external_eval.py

# Experiment 09. Requires local views from the first two commands above.
python reversal_data.py
python reversal_train.py
python reversal_eval.py
python schedule_audit.py
python report.py

# Experiment 05. The online and target networks stay frozen.
python decision_data.py  # collect histories and both actual four-tic futures
python decision.py       # score interventions and probe frozen features
python decision_stats.py # bootstrap matched changes from the margins
python report.py         # rebuild the offline report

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

To verify Experiments 06–09 without training, run `python plan_eval.py`, `python reversal_eval.py` and `python schedule_audit.py` with the committed results.

For the original pilot, follow [the separate instructions](PILOT.md). Running the commands replaces the corresponding outputs. To rebuild just the interactive report, use Python's standard library and the committed measurements with `python report.py`.

## Keeping this useful

Each new run gets a [numbered note](docs/template.md). Commit the question, comparison, sample and stopping rule before evaluating on fresh seeds. Append what failed and what changed, link the raw outcomes and add a row above. Keep all branches from a seed in one split. Seeds 0–9459 have been used. Start new held-out work at 9460 or later and check for matching histories.

**Research decision.** Close this comparison. The extra training loss missed its prespecified bar. The grid and intervention tests are worth keeping as a benchmark for checking whether a proposed improvement survives changes to action timing, task and training objective.
