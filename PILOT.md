# Last Tic

**Can a world model tell when you still have time to change the outcome?**

In ViZDoom, the player in seed 122 dies on tic 127. Start moving left ten tics early and you live. Start nine tics early and you die on tic 125. Start eight tics early and you live again.

[Open the interactive results](index.html) in a browser. Move the slider one step either way. The page runs offline and shows measured outcomes for all 17,920 branches. There are no game assets in this repo.

## The pilot

I used [ViZDoom's Take Cover scenario](https://vizdoom.farama.org/main/environments/default/) and the default free game data that ship with ViZDoom. For seeds 0–255, let the player stand still until death at time T. For each of the preceding 35 tics, replay the seed and the exact input history up to that point, then hold left or right until death or T + 35. A rescue means being alive at T + 35, one second beyond the original death. We count completed action tics after episode start. The starting engine clock reads 1.

The collector checks the screen and health against the original run at every fork. A second path through the engine replays seeds 122 and 160 one tic at a time. A different action can change subsequent random draws. This measures what the seeded engine does with different inputs. It does not guarantee identical events after divergence.

| Time before death | Neither works | Left only | Right only | Both work |
|---|---:|---:|---:|---:|
| 5 tics | 222 | 18 | 16 | 0 |
| 7 tics | 92 | 86 | 78 | 0 |
| 10 tics | 1 | 73 | 67 | 115 |
| 28 tics | 0 | 0 | 0 | 256 |

The median latest successful start was seven tics, or 200 ms. At two seeds (122 and 160), there was a failed start between two successful starts, even allowing either direction. A binary search for a single cutoff can miss a rescue. Of 14,110 branches alive at T, 189 died by T + 35. The survival horizon matters.

## How far can one frame get?

Pick the direction seven tics before death. Downsample the 160 × 120 RGB image to 40 × 30. Subtract the mirrored right half from the left half. Fit ridge regression with penalty 1 and no intercept on 192 idle seeds to predict right survival minus left survival. Choose right for a positive prediction. No health, projectile coordinates, action history or seed goes into the regression.

The 7-tic task was chosen after examining the pilot. On the remaining 64 pilot seeds the model picked the successful move in 43 of 45 cases with one successful direction. Freeze it and run two tests on fresh seeds 256–511. In the second, alternate left and right every 12 tics before the fork, starting left for even seeds and right for odd seeds. Each policy gets its own original death time.

| Before intervention | Always left | Always right | Linear model | Best of two in hindsight | Correct when only one works |
|---|---:|---:|---:|---:|---:|
| Idle | 101/256 | 69/256 | 164/256 | 170/256 | 164/170 (96.5%) |
| Moving | 97/256 | 88/256 | 148/256 | 185/256 | 148/185 (80.0%) |

These numbers measure direction selection at a privileged time. At seven tics the two fresh tests each have zero cases where both actions work. Changing the policy changes the situations encountered and which cases are decisive. The gap alone cannot establish that the model is missing velocity. There is one scenario, one fitted model and a narrow action menu. A player might have other ways out.

## The larger experiment

This section records the proposal from the pilot. See the [research log](README.md) for the completed comparisons and their limits.

[Snakeformer](https://github.com/mcrimi/snakeformer) showed how frame accuracy can hide a broken game. [GameNGen](https://arxiv.org/abs/2408.14837) demonstrated real-time neural Doom simulation. [Twin Rollouts](https://arxiv.org/abs/2608.08982) formalizes branching with shared noise. The question here is whether the quality of a model's imagined futures predicts its ability to intervene in time.

**Give the model one override per episode.** It sees the player's recent frames and actions as they happen. Every tic it can wait, or take control for 35 tics with one maneuver. It sees no countdown. Start with held strafes, then test braking, reversals and short bursts. Return control to a scripted player on a fixed schedule. Fix the scoring horizon at episode start. Include runs that survive without help. For each policy and seed, replay waiting and each possible intervention time and maneuver. Measure survival gained over no intervention, unnecessary interventions that turn wins into losses, and how much of the best available gain the model recovers. Report the hindsight ceiling separately since it has future information.

**Spend the same simulator budget three ways.** Compare independent gameplay, random forks, and forks chosen where models disagree about the best action. Match the number of transitions used in training and separately log prefix replay cost and the number of independent starts. Include a control that strips pairing metadata from the same branch data. Hold out entire seeds, player policies and eventually maps. Keep every sibling branch in the same split.

**Make the cheap model hard to beat.** Compare a single frame, a short history with actions, a direct survival predictor and a learned simulator that rolls out alternatives. Also give a diagnostic model the true velocity. Compare future-frame error against actual survival gain. Bootstrap whole seeds, rerun training with multiple initializations and report the uncertainty of paired differences. If a short history and direct prediction match simulation across held-out policies, that is a useful result about when expensive rollouts pay off.

**The demo.** Let a visitor play, freeze their run, mark their last available rescue under the tested maneuvers, and scrub the real and predicted branches side by side. Show the precise moment a visually convincing prediction recommends the losing move. This is the proposed next experiment. The current explorer contains the pilot outcomes only.

## Reproduce

Tested on Linux with Python 3.12. To read the results with no dependencies, run `python analyze.py` or open `index.html`. To rerun the engine and baseline from this directory, use the following commands.

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python collect.py
.venv/bin/python analyze.py
.venv/bin/python probe.py
.venv/bin/python explorer.py
```

The default collector starts three workers. Use `--workers 1` for a serial run. The scripts replace their corresponding CSV and HTML files. The explorer and probe expect the full default collection. To smoke-test without replacing it, run `python collect.py --episodes 4 --out sample.csv` in the virtual environment.

- [branches.csv](branches.csv) records seed, original death, lead time, direction, alternate death and health before acting. A blank alternate death means the run survived the observation window.
- [transfer.csv](transfer.csv) records one row per fresh seed and prior policy. L and R indicate survival through T + 35. Choice is the frozen model's selected direction.
