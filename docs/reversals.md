# 09 · Is the forecasting penalty real?

[Jump to results](#results) · [Reproduce](#reproduce)

## Follow-up plan before held-out collection

The primary gain predicted in [06–08](plans.md) failed. On four unseen double reversals the JEPA-style auxiliary loss trailed direct by 3.7 points in Doom and 19.6 points in Catch. In Catch all three fits lost. Shuffled futures performed similarly. The Catch difference was especially large on B25. This justifies the prespecified failure investigation. There are two reasons to hesitate.

1. The seven training commands span only six dimensions. After training exclusively on odd reversal times, the actions at tics 2 and 3 are identical in every training plan. So are 4 and 5, 6 and 7, 8 and 9. The first plan projection can assign different weights within those pairs without changing any training prediction. Testing on four schedules may magnify this problem.
2. A squared error on the policy bottleneck can alter optimization even with no information about the real future. It includes a penalty on the squared length of the predicted vector.

### Design

Freeze the earlier objectives, architecture, initializations, minibatches and unselected final epoch. Reuse the training scenes. In each environment test on 800 fresh seeds (7860–8659 Doom, 8660–9459 Catch) at the same velocity and lead distribution. Enumerate **all 36** pairs of distinct reversal times drawn from 1–9 tics. Always execute both mirror directions. Disclose missing images and input matches. Test never trains any readout. No further tuning.

- **Original coverage.** Reuse H, W and five odd reversals per scene.
- **Expanded coverage.** Keep H and W. For training scene index i starting at zero, take five cyclically consecutive reversals starting at 1 + (i mod 9) and wrapping around after 9. This covers all ten command dimensions at the same number of labels, training scenes and optimizer steps. Each schedule column varies by scene, so shuffle targets across scenes with the same schedule only on original coverage. Omit shuffled on expanded coverage.
- **Interventions.** Compare direct, JEPA, the original shuffled control, a zero-target control (same coefficient and mask, penalize the bottleneck's mean squared length alone), and JEPA with a separate trainable linear projection from 64 to 64 initialized to identity plus zero bias before the forecasting loss. The policy head still sees the original features. Report JEPA at one tenth of the loss weight as a sensitivity check. Keep the decoder out of scoring. The projection adds 4,160 training parameters.
- **Primary follow-up.** On Catch with expanded coverage, does the original auxiliary objective still hurt decisive accuracy by at least five points with a paired 95% interval below zero? Compare the projection and zero-target control with the original objective to distinguish useful supervision from a penalty on the shared features. Evaluate the same contrasts in Doom. Use ensembles, individual fits, 4,096 whole-seed resamples and the same balanced strata as before. Report full grid, the original four schedules and the other 32 separately. The full grid includes easier and harder cases. Changes on the original four use new test seeds.
- Treat other contrasts as exploratory. If a penalty survives, report how specific it is. Do not infer a general failure of JEPA from this joint training objective. Close this round after the follow-up regardless of sign.

## Results

**A small change in benchmark design reversed the Doom ranking. The Catch penalty survived.** I would close this round here. There is no repeatable five-point advantage to training this policy to forecast. There is a useful result about how easily a fixed set of action sequences can misrepresent a model's ability to generalize.

The [follow-up protocol](https://github.com/mcrimi/doomed/blob/1eea7ce/docs/reversals.md) was fixed after the first two tasks, before evaluating this new sample. This is a new test of the same tasks and training scenes. Each task has 800 new test scenes, 36 two-turn schedules per scene and two mirrored options per schedule. No two-turn schedules appear in training.

![Change from adding a latent prediction loss in Catch, for each pair of turn times](reversals.png)

[Download the repo](https://github.com/mcrimi/doomed/archive/refs/heads/main.zip), open **doomed.html** and choose **Plans**. The grid lets you switch worlds, training schedules and losses. For example, turning at tics 2 and 5 in Catch gave the direct scorer 243 correct decisions to the latent model's 176 out of 348. Turning at tics 3 and 8 gave them 19 and 21 out of just 44. Each estimate has a different denominator.

### Primary follow-up

Expanded training replaces the same five odd reversal times in every scene with a rotating selection of five of the nine possible single turns. Hold and delayed start stay in each training scene. Both versions use 1,600 scenes, seven menus per scene, both mirror outcomes and 1,000 optimizer steps per fit. Expanded coverage raises the command matrix rank from 6 to 10.

| Accuracy on one-winner cases | Doom, original | Doom, expanded | Catch, original | Catch, expanded |
|---|---:|---:|---:|---:|
| Direct outcome training | 94.73% | 94.15% | 86.08% | 84.17% |
| + latent forecast | 95.67% | 95.01% | 78.80% | 77.79% |
| + shuffled forecast | 95.57% | — | 79.09% | — |
| + penalty toward zero | 94.96% | 93.65% | 82.90% | 81.34% |
| + forecast through separate projection | 95.50% | 95.37% | 82.34% | 83.27% |
| + forecast at one tenth weight | 94.67% | 94.75% | 84.25% | 83.31% |

**Catch, expanded.** The latent objective lost 807 decisions, with 9,837/12,646 correct versus 10,644/12,646 direct. The change was **−6.38 percentage points** with paired 95% interval [−8.03, −4.69]. This meets the planned criterion of an estimated penalty of at least five points and an interval below zero. The interval includes penalties smaller than five. All three individual fits lost, by 5.2, 5.1 and 8.1 points. Balanced accuracy was 77.91% versus 84.21%. Across all 28,800 plan comparisons, including cases where both choices succeed or both fail, catch rate fell from 40.66% to 37.85%.

**Doom, expanded.** The latent objective gained 46 decisions, 5,085/5,352 versus 5,039/5,352 direct. The change was **+0.86 points** [0.04, 1.70]. Balanced accuracy rose from 92.26% to 94.28%. Overall survival rose from 66.94% to 67.10%. With original training coverage the true forecast was only 0.09 points ahead of the shuffled control, interval [−0.41, +0.63]. The Doom result does not establish that pairing predictions with the correct scene caused the improvement.

### What happens when the forecast gets its own output layer?

In Catch, expanded coverage, the same loss behind a learned projection recovered **5.48 points** [4.13, 6.92] relative to the original latent objective. Using one tenth the loss weight recovered **5.53** [3.94, 7.15]. They finished 0.90 and 0.85 points behind direct, with both intervals crossing zero. Neither is a demonstrated improvement over the direct baseline.

For an output z and a fixed target t, squared error contains a penalty on the size of z and an alignment term, plus a constant. The zero-target control keeps only the size penalty. It lost 2.83 points to direct [−4.33, −1.29] in Catch. With original coverage, shuffling the future across scenes did almost as poorly as predicting the correct one. Forcing the decision features to serve a second purpose has a cost here. These controls do not separate every possible mechanism. Projection adds parameters, the target encoder evolves and changing the loss weight changes optimization. This is an auxiliary JEPA-style objective in small, jointly trained networks. No claim about JEPA generally, a separately pretrained model or planning by search follows from it.

### Would a different benchmark have changed the answer?

I fixed the first four two-turn schedules in 07 before scoring. Evaluating those same schedules on the new seeds and comparing with the remaining 32 reveals the sampling issue.

| Latent minus direct, points | First four | Other 32 | All 36 |
|---|---:|---:|---:|
| Doom, original coverage | −4.80 | +1.19 | +0.93 |
| Doom, expanded | −3.93 | +1.07 | +0.86 |
| Catch, original coverage | −14.87 | −6.32 | −7.28 |
| Catch, expanded | −10.59 | −5.85 | −6.38 |

As an **exploratory audit after scoring**, I enumerated every choice of four schedules from 36 and pooled correct counts over decisive cases, exactly as in the original test. This uses the same fixed ensembles and scenes for every subset.

| Four schedules chosen from 36 | Latent wins | Direct wins | Ties |
|---|---:|---:|---:|
| Doom, original coverage | 39,704 | 17,467 | 1,734 |
| Doom, expanded | 38,680 | 18,613 | 1,612 |
| Catch, original coverage | 1 | 58,903 | 1 |
| Catch, expanded | 0 | 58,905 | 0 |

In Doom with expanded coverage, **31.6%** of the subsets favor direct even though the full grid favors latent. In Catch every four-schedule subset favors direct, though there is one individual schedule where latent wins. These overlapping subsets are a sensitivity calculation. They do not constitute 58,905 independent experiments or a significance test. [Enumeration code](../schedule_audit.py) · [Counts and quantiles](../plans/panels.csv)

### Checks and limits

- Decisive comparisons came from 515 of 800 Doom seeds and 783 of 800 Catch seeds. Per-schedule counts ranged from 31 to 296 and 44 to 446 respectively. Bootstrap intervals resample whole seeds with every schedule and both scores kept together. They condition on the three fitted networks and this fixed grid. Secondary comparisons are exploratory.
- Two new Doom histories matched training exactly. No new Doom history matched the 07 test set. No Catch histories matched either split. Removing exact matches leaves the expanded effects unchanged at two decimals. Matching uses the pooled input array before grayscale conversion.
- In the additional training and test forks, 5,476 Doom frames and zero Catch frames at +4 or +8 were unavailable. Only available frames are used for the training loss. No test frame after the decision enters the models. Missing future targets can signal that an action failed in Doom. This potential confound is absent in Catch.
- The rotated schedules cover more possible turn times but sample each less often. A single turn and two turns are different tasks. The visual dynamics, objective, difficulty and outcome frequencies all change between Doom and Catch. The Catch result establishes a failure in one other task. It does not identify which difference between worlds caused it.

### Reproduce

A separate training and evaluation run from the same collected views reproduced the 06–09 logits, margin archives, metrics, intervals and timing and schedule tables byte for byte on this CPU environment. That check retrained 42 fits for 07–08 and 66 for 09. The [tests](../test_plans.py) also replay sample branches, check target masking, validate action symmetry and rebuild the full-grid comparisons from the published margins.

First run the [06–08 collection commands](plans.md#reproduce) to recreate local views. Then run the following in the repository root.

```sh
python reversal_data.py
python reversal_train.py
python reversal_eval.py
python schedule_audit.py
python report.py
python -m unittest -v
```

[Collection](../reversal_data.py) checks that the extra training branches use the same histories. [Training](../reversal_train.py) reuses the matched policy code. [Evaluation](../reversal_eval.py) needs only the committed grid CSVs and score archives. The archives contain signed left-minus-right margins per training variant with axes initialization (17, 29, 43), scene in ascending seed order and schedule in lexicographic order B12 through B89. Average across the first axis for the ensemble. Grid CSVs begin with 6,400 additional training comparisons followed by 28,800 test comparisons. The per-schedule tables contain correct counts and denominators.

| Evidence | Doom | Catch |
|---|---|---|
| Labels and availability | [grid](../plans/doom_grid.csv) | [grid](../plans/catch_grid.csv) |
| All score margins | [NPZ](../plans/doom_grid_margins.npz) | [NPZ](../plans/catch_grid_margins.npz) |
| Individual fits and ensembles | [metrics](../plans/doom_grid_metrics.csv) | [metrics](../plans/catch_grid_metrics.csv) |
| Differences with paired intervals | [contrasts](../plans/doom_grid_intervals.csv) | [contrasts](../plans/catch_grid_intervals.csv) |
| Correct decisions by turn time | [schedules](../plans/doom_grid_schedules.csv) | [schedules](../plans/catch_grid_schedules.csv) |
