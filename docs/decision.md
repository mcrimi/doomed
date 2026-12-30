# 05 · Where does the dodge break?

[Results](#results) · [What the transition gets wrong](#what-the-transition-gets-wrong) · [Reproduce](#checks-and-reproduction)

## Plan before scoring

[Experiment 04](velocity.md) found one correct pair in 426 cases where reversing fast lateral motion reversed the only escape. A probe could read velocity from the input history. This experiment tests which parts of the frozen Action JEPA pipeline still contain useful information.

Write L and R for the two predicted 32-dimensional embeddings four tics ahead. Each fit scores an action with the same affine function. The left advantage is therefore

    score(L) − score(R) = w · (L − R)

The common part M = (L + R)/2 cancels exactly. A successful probe on both futures together could read M while the deployed rule can only read D = L − R. Test the information available at both stages, then actually change one component at a time.

### Fixed sample

Use the same room, engine checks, positive-left convention and first-damage clock as 04. Hold either direction for 42 tics starting seven tics early. Record both real frames at +4. Never give these frames to a deployable model. If either is unavailable, retain the predicted decision and omit that fork from all comparisons involving the observed pair. Record exact pooled input matches with original training and the new fit split. Keep all seeds and report sensitivity after removing matches. Stop on replay drift, failed kinematics or mismatched weights, preserving seeds through technical fixes.

- Fit diagnostic regressions only on seeds 2644–2803 at projectile speeds 7, 10, 16 and player velocities −3, −1, 0, +1, +3. These are new outcome labels. No encoder, transition, original score or ensemble weight changes.
- Test seeds 2804–3059 at shot speed 10 using the original pulse, shot speed 13 using the original pulse and shot speed 10 using a different approach to the same position and velocity. Cross all three conditions with velocities −4 through +4. No ±4 or ±2 cases in fitting. The alternate pulse uses analog inputs (7, −6, −6, −3, −11) times requested velocity for (5, 3, 3, 3, 2) tics. Calibrate on old seed 1 only.
- Primary endpoint is the fraction correct on **both** members of matched ±4 pairs with opposite unique escapes at speed 10, original pulse. Secondary endpoints are accuracy on decisive forks and survival including ties between actions, stratified by magnitude and condition. A tied score earns half a correct decision. Multiply credits for paired success. Use 4,096 paired bootstrap draws of entire test seeds for 95% intervals on changes vs frozen, conditional on fits. Report denominators. The alternate pulse and speed 13 are transfer checks on the same seeds.

### Interventions and controls

1. Reproduce the deployed ensemble using the verified Experiment 03 snapshot. Average margins over fits 17, 29 and 43. Confirm that D alone reproduces the score gap. For each fit, predict signed starting velocity with standardized ridge probes on input history, predicted M, D and the ordered pair, plus the same summaries of real +4 frames encoded by the original moving-average target. Report held-out R² and absolute error, with shuffled velocity as a control.
2. **Replace only the scorer.** Fit the original shared survival ridge on the fresh calibration sample with the original penalty and centering. Also fit a linear rule on D alone to predict left minus right survival. Use no intercept or centering for D so this rule is exactly realizable by a shared linear scorer. Fit the same target on M alone, ordered (M,D) and input history with intercepts. These allow different roles for the branches. Standardize these diagnostic features on fit only (root mean square for D), ridge penalty 1 throughout. Include shuffled outcomes for the D rule. No hyperparameter search.
3. **Replace only the transition output.** Feed the actual encoded +4 frames into the original frozen scorer. Its training distribution was predictions, so this swap alone can mislead. Also compare predicted and real features with separate, matched shared, D, M and joint readouts trained on the same complete fit cases. Check whether the predicted change in D under momentum reversal points in the same direction as the observed change via cosine similarity on the primary pairs. Actual futures are a privileged diagnostic.
4. If rescoring predicted D repairs decisions, the frozen transition retains decision-relevant information even within the original scoring architecture. If M or joint helps much more, test for information canceled by shared scoring. If predicted features consistently trail real features under matched readouts, that supports a transition limitation. Both effects can coexist. Weak linear decoding cannot prove information is absent. A successful outcome probe may exploit motion shortcuts and does not establish faithful dynamics.

## Results

**The transition retains a readable motion signal. It often predicts the wrong change in the action difference, and the original scorer uses the signal poorly.** Both problems show up on the same fights. The [protocol](https://github.com/mcrimi/doomed/blob/eff961f/docs/decision.md) preceded collection. The breakdown of score changes below is exploratory.

Take the first test seed, 2804. The player arrives at the center moving right at four units per tic. Only continuing right saves them. Arrive moving left at the same speed and only left saves them. A positive score gap favors left.

| Starting motion | Only escape | Original score gap | New shared scorer, same predictions |
|---|---|---:|---:|
| Right | Right | −0.232 | −0.308 |
| Left | Left | −0.357 | +0.229 |

The frozen controller favored right even more strongly when the player needed to go left. Changing the scorer alone fixed this pair. [Inspect the margins](../decision/margins.csv).

### Two interventions on the same fights

At normal shot speed, 133 of 256 test seeds offered opposite unique escapes at ±4. A pair counts only if the controller gets **both** decisions right. The top two rows below show the original and refitted shared scoring rule. The remaining rules directly regress the left–right survival difference.

![Paired decision results by scorer and source of the two futures](decision.png)

[Download the repository](https://github.com/mcrimi/doomed/archive/refs/heads/main.zip) and open **doomed.html → Decision** to inspect each bar and switch conditions.

| Change from deployed controller | Both right / 133 | Change in percentage points, paired 95% interval |
|---|---:|---:|
| None | 2 | — |
| Refit shared survival scorer on predictions | 52 | +37.6 [29.6, 45.7] |
| Substitute actual +4 embeddings, keep original scorer | 50 | +36.1 [27.3, 44.7] |
| Substitute actual +4 embeddings and fit shared scorer on them | 105 | +77.4 [70.1, 84.4] |
| Score predicted difference D directly | 82 | +60.2 [52.2, 68.3] |
| Score predicted average M directly | 105 | +77.4 [70.1, 84.3] |
| Score predicted M and D jointly | 87 | +63.9 [55.9, 71.8] |
| Score the input history directly | 101 | +74.4 [66.9, 81.6] |
| Score predicted D with shuffled outcome labels | 0 | −1.5 [−3.8, 0.0] |

**The gains overlap.** Of the 131 pairs the original controller missed, 46 could be fixed by either swap alone. Four improved only with the new scorer, four only with real futures and 77 with neither single change. Adding the two gains would count many of the same cases twice. [Cross-tabulations](../decision/swaps.json) give counts in the order neither, observed only, scorer only, both.

**The objective matters.** The difference-only rule is still a shared linear scorer. Its improvement to 82 shows how much useful information survives in D. It changes both the training objective and feature scaling, so the gain over 52 cannot be assigned to either alone. The rule using only M reads exactly the component that cancels from the original decision. It can choose a side from a motion cue even if the action-conditioned forecasts are poor.

**Real futures are privileged.** The original scorer was trained on predictions. Feeding it observations changes the input distribution. In the better matched comparison, separate shared scorers trained on their respective inputs give actual futures a 39.8 point advantage [28.2, 51.4]. For difference-only rules the gap shrinks to 9.8 points [−0.8, 20.6]. For average-only rules it is −5.3 [−13.7, 3.4]. There is no uniform advantage across scoring rules.

### What the transition gets wrong

A linear probe reads the signed **starting** velocity from the difference alone with R² of 0.832. Removing the shared component does not erase the cue. The table averages per-initialization scores across all nine velocities. MAE is in map units per tic at shot speed 10 with the original pulse.

| Features | Normal R² | MAE | Faster shots R² | Alternate pulse R² |
|---|---:|---:|---:|---:|
| Three-frame history | 0.929 | 0.488 | 0.906 | 0.907 |
| Predicted D | 0.832 | 0.732 | 0.733 | 0.807 |
| Predicted M | 0.823 | 0.760 | 0.743 | 0.819 |
| Predicted ordered pair | 0.881 | 0.596 | 0.845 | 0.882 |
| Actual D | 0.688 | 0.944 | 0.764 | 0.689 |
| Actual M | 0.722 | 1.000 | 0.764 | 0.722 |
| Actual ordered pair | 0.741 | 0.829 | 0.803 | 0.742 |

All seven normal-condition shuffled-label controls have negative mean R². [Per-fit probe scores](../decision/probes.csv).

Now compare how momentum **changes** the two predicted action outcomes with how it changes the encoded simulator outcomes. For each pair compute D(+4) − D(−4), once from predictions and once from observed +4 frames. Both use the coordinates of the target space the model was trained to predict. A cosine of +1 means the changes point the same way, 0 means perpendicular, and −1 means opposite.

- Mean cosine was **−0.674** across the 133 pairs and three fits. The individual means were −0.754, −0.632 and −0.636. The cosine was negative in 398 of 399 measurements. These are repeated fits on the same 133 seeds.
- The mean length of the predicted change was 2.19, versus 7.54 for the actual change. At faster shot speed the mean cosine was −0.666. With the alternate pulse it was −0.676. [Pair-level alignment](../decision/alignment.csv).

This is a failure to predict a change in a learned representation. It does not imply reversed physical motion in a generated scene. A new regression can learn to read a systematically distorted signal. Decoding velocity and forecasting its consequences answer different questions.

### Why moving the score in the right direction can still fail

After scoring, I split each pair of left-minus-right margins into an offset and a response. At ±4 every primary pair favored continuing in the current direction. Write g₊ for the margin when moving left and g₋ when moving right.

    offset   = (g₊ + g₋) / 2
    response = (g₊ − g₋) / 2

Both decisions are correct when the response exceeds the absolute offset. There were no ties. The [response file](../decision/responses.csv) also handles reversed labels by orienting the response toward the winning side at +4.

| Scorer on imagined futures | Wrong direction or no shift | Correct direction, too small | Both right |
|---|---:|---:|---:|
| Original | 72 | 59 | 2 |
| Refit shared scorer | 0 | 81 | 52 |
| Difference only | 0 | 51 | 82 |
| Average only | 1 | 27 | 105 |

The refitted shared scorer responded in the correct direction in every pair. In 81 pairs a persistent preference for one side still dominated the response. This explains why the velocity probe and the pair score can look so different.

### Generalization and limits

| Scorer | Normal pairs / 133 | Faster pairs / 134 | Alternate pairs / 133 | Normal decisive / 879 | Normal survived / 2,304 |
|---|---:|---:|---:|---:|---:|
| Original | 2 | 0 | 2 | 489 | 1,624 |
| Refit shared | 52 | 49 | 52 | 769 | 1,904 |
| Difference only | 82 | 87 | 82 | 818 | 1,953 |
| Average only | 105 | 93 | 98 | 838 | 1,973 |
| History only | 101 | 106 | 107 | 842 | 1,977 |
| Actual futures, original scorer | 50 | 27 | 50 | 413 | 1,548 |
| Actual futures, refit shared | 105 | 124 | 105 | 840 | 1,975 |

The last two columns include **all velocities**. Substituting real futures into the original scorer helps the primary pairs but hurts overall. History alone is competitive throughout. The alternate pulse changes the approach, with the same survival labels on all 2,304 forks. The test conditions share seeds and provide no independent replication. Intervals in [the complete table](../decision/results.csv) condition on these trained models and use no multiplicity correction.

At ±4, always continuing in the current direction solves the primary test. Every new scorer here had access to calibration outcomes, unlike the original controller. The experiment demonstrates a repair with additional labels and diagnoses what a linear decision can use. It cannot prove that the replacement scorer reasons about collision physics. For the next test, find matched cases with the same motion where a small timing change makes continuing the wrong choice. Compare against history and momentum shortcuts.

### Checks and reproduction

All 2,400 calibration and 6,912 evaluation forks passed the position, velocity, reference-shot and branch replay checks. All 18,624 action branches had an available frame at +4. Calibration used five velocities and three shot speeds. Evaluation crossed nine velocities with three conditions. Only survival outcomes train the new scoring rules. Engine velocity labels train separate diagnostic probes.

- Five calibration histories matched the original training set. Of the normal test histories, 4 matched original training and 10 matched calibration, with 13 distinct affected rows. Faster shots had zero matches and the alternate pulse had five affected rows. Removing matches leaves all 133 primary pairs intact. Across all normal velocities it leaves 878 decisive cases, of which the frozen controller gets 488 right and the new shared scorer gets 768 right. The `fresh` subset excludes matches to either fit set.
- The 133 primary input pairs are distinct. Neither member of any primary pair exactly matched a pooled history from 04. Similar scenes can still recur.
- The original online models, centering vector and scorers come from the [verified frozen snapshot](../transfer/frozen.npz). [Target weights](../decision/targets.npz) are the original moving-average encoders from 01. Export checked every corresponding online tensor and normalization against the snapshot. The target encoders reproduced all six original Action JEPA scene-matching scores exactly. The ensemble decision margins matched the deployed scorer, including every choice.
- A second run in a clean directory reproduced all numerical CSVs and the swap summary byte for byte in this CPU environment.

From the repository root with [dependencies installed](../README.md#reproduce), run the following.

```sh
python decision_data.py
python decision.py
python decision_stats.py
python report.py
python -m unittest -v
```

[Collection](../decision_data.py) regenerates local `decision/views.npz` plus [fork labels](../decision/forks.csv). [Inference](../decision.py) verifies the target manifest, writes test margins and runs the probes. [Statistics](../decision_stats.py) rebuilds the comparisons from the committed margins without running the engine. Each row in the margins file identifies a seed, condition, shot speed and signed velocity. Positive scores favor left. The real columns use simulator frames and are diagnostic only.

Optional [historical audit](../decision_audit.py) requires `forks.npz` from `python dataset.py` and `velocity/views.npz` from `python motion.py` alongside the new local views. Run `python decision_audit.py` to check the original matching scores and pooled history overlaps. No training checkpoints are needed to reproduce the reported interventions.
