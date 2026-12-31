# 06–08 · When does predicting a future help?

[Jump to results](#results) · [Reproduce](#reproduce)

## Protocol before fresh collection

[05](decision.md) showed the scorer could miss a strong cue. The primary ±4 test was solvable just by following momentum. This series asks whether explicit future supervision helps a controller compare action sequences it has never trained on. It tests an advantage of learning to predict, not a logical requirement for planning.

**Design work.** On old seeds 0–159 I tried reversing after 1 through 9 tics. Only two adjacent schedule changes directly flipped the sole escape. On old seeds 0–249, 43 cases had opposite unique escapes when turning after 2 versus 8 tics. All 43 could be solved from the initial velocity and schedule. These pilots inform the design only.

### 06 · Remove the easy answer

Collect in Take Cover, original room, shot speed 10. Use 1,600 fit seeds 3060–4659 and 800 test seeds 4660–5459. Each consecutive block of 20 covers leads 8–12 tics before first idle damage, crossed with initial velocities 0, −1, 0, +1 in map units per tic. Use the pulse and checks from 04. Fix one three-frame history per seed. For each plan compare two mirror actions, starting left versus starting right. H holds, W coasts for one tic then holds, Rk reverses after k tics, Bij reverses after i and again after j. Hold the last command until 35 tics past reference damage. Record actual RGB at +4 and +8 where the player is alive and survival at the common endpoint.

- Fit menus H, W, R1, R3, R5, R7, R9. Test H, W, R2, R4, R6, R8, B17, B25, B48, B14. The four B menus require a second reversal unseen during fitting. Models receive the first ten commands, whose last value repeats. Check identical replays, initial states, sample counts, pooled input overlap and terminal frames. Keep all outcomes. Never pass labels, time, velocity or simulator state to visual models.
- Count changes in the successful set and direct unique-winner flips for H vs W. Also count R2 vs R8 flips, with the known sign-and-schedule shortcut. If fewer than 80 seeds flip for H vs W, retire one-tic flips as the main challenge.
- For each unseen menu, condition on **exactly the same lead, starting velocity and menu**. Pair opposite unique winners within each stratum in ascending seed order, each seed at most once per menu. Report pairs solved on both sides. Also compute balanced accuracy by weighting each winner equally per stratum, weighting strata by the smaller class count. A strategy depending only on these three variables must score 50% balanced accuracy. Count pairs per family. Require at least 80 pairs across unseen menus, and 200 decisive B decisions from at least 100 test seeds, before calling this setting usable. Evaluate the models even on a sparse split, but flag it.

### 07 · Matched predictive and direct policies

Use the same history encoder, plan input, hidden layers and survival head, same initial weights within each run, fit cases, training steps and labels. Compare direct outcome supervision with the addition of (a) latent future prediction via a moving-average encoder (JEPA) or (b) pixel prediction. No future observations at decision time. Include a shuffled-future control, a plan-only baseline, a last-frame baseline, a direct history policy without plans, and the simulator ceiling. Fix architecture and optimizer in a second protocol entry before fitting any models. Use three fixed training seeds and average logits before comparing actions.

Primary endpoint is **accuracy among decisive B decisions**. Report all-menu survival, familiar vs unseen single reversal vs unseen double reversal, balanced and matched results, and average precision for H vs W changes ranked by largest absolute change in survival probability across the directions. A tie in a choice earns half. Resample whole test seeds (4,096 paired draws) for the primary differences. Compare to direct, conditional on fitted networks. Report individual fits and sensitivity excluding training overlaps. No hyperparameter search on test outcomes.

### 08 · Change the mechanics

Repeat with separate training in a second simulator with different physics, a bouncing target and a moving catcher. Use the same menus and endpoints for analysis, budget and controls. Freeze the second environment before collecting its test sample. This tests replication of the learning effect across tasks, not zero-shot transfer of weights.

### Decision rule

Use JEPA minus direct as the single primary comparison. Require a gain of at least five percentage points with a paired 95% interval above zero on unseen double reversals, a positive balanced difference and improvement over shuffled supervision to call a result promising. Require the same in both settings to claim replication. Treat pixels and secondary metrics as exploratory. Investigate a large reproducible failure or a promising one-domain effect with a separate held-out follow-up. Otherwise stop scaling, write up the result and keep the data reusable. No checkpoint selection, replacement of inconvenient seeds or tuning on test outcomes.

### Fixed learning and replication details

All visual policies are trained from scratch. Use the same 40 × 30 grayscale inputs (mean RGB), subtract the training history mean image and divide by one training residual RMS. Encode each of three frames at t−4, t−2 and t with a shared 1,200 → 64 → 32 MLP with layer normalization and GELU between layers. Append ten signed commands and use a 106 → 128 → 64 MLP (GELU hidden) to produce two 32-vectors. The score head is 64 → 32 → 1 with GELU, one logit per action. Train on binary outcome loss for both sides plus half-weight binary ranking loss on decisive rows (zero contribution for the other rows, average over all rows).

The JEPA-style variant adds 0.25 times mean squared error to the per-vector layer-normalized +4 and +8 embeddings of a stopped exponential moving average encoder, retention 0.98. Mask unavailable frames. No terminal padding loss. Shuffle control exchanges target scenes and their masks within each minibatch, keeping menu and side. Use a random nonzero cyclic offset. The pixel alternative predicts mean-centered grayscale futures through a shared 32 → 1,200 linear decoder used only at training time, same loss weight. These are auxiliary objectives on the same predictive bottleneck. They test the value of explicit predictive training, not a comparison of search algorithms. Pixel training has extra decoder parameters. A last-frame direct model repeats the final observation, the history-only model receives the sign of the initial choice repeated ten times regardless of menu, and plan-only receives blank images.

Use AdamW (learning rate 0.001, weight decay 0.01), 20 epochs, 32 scenes per batch with all seven menus and both sides, seeds 17, 29, 43, identical minibatch orders. Use the final weights. Store raw test logits and per-fit metrics. The H/W average precision control ranks by the change frequency at each lead on calibration data. Group equal thresholds when computing average precision. Report the test velocity/lead/menu table with hindsight as an upper bound for rules using just those variables.

**Second environment.** Independent seeds 5460–7059 for training, 7060–7859 for test. Render a 40 × 30 arena, fixed center start x=19.5, positive velocity to the left. A target moves down 1.6 pixels per tic to reach y=26 at the chosen lead. It starts uniformly on [1,38] horizontally with random signed speed of magnitude uniform on [0.8,3.2] and reflects off those limits. Catcher velocity updates as 0.78 times old velocity plus 0.65 times signed command, then position subtracts velocity. Clamp center to [4,35] with speed reset at a wall. Catch if horizontal gap at arrival is at most five pixels. Render prior catcher positions by constant-velocity extrapolation. No outcome marker in future images. This is a separate task with separate weights, where the player must intercept instead of evading. All 08 thresholds and model choices are frozen before either model comparison.

## Results

**Direct outcome training wins the primary comparison.** Adding a JEPA-style future loss to the same decision network offers no reliable gain in Doom. It hurts substantially in the independent catching task. The [initial protocol](https://github.com/mcrimi/doomed/blob/58c6949/docs/plans.md) and [fixed training details](https://github.com/mcrimi/doomed/blob/55c03fb/docs/plans.md) preceded scoring.

### 06 · How much of the shortcut survived?

Both environments cleared the support thresholds. A decision is decisive when exactly one of the two mirrored plans succeeds. The two plans differ only in which side goes first. For example, B25 starts in one direction for two tics, reverses for three, then resumes its initial direction. The agent sees its history and the full ten-command candidate. It gets neither a clock nor access to the simulator.

| Test on 800 scenes per task | Doom | Catch |
|---|---:|---:|
| One tic of waiting changes the successful set | 109 | 45 |
| One tic swaps the sole winning side | 0 | 0 |
| Reversing after 2 versus 8 tics swaps the sole winner | 33 | 183 |
| Opposite-winner pairs matched on lead, motion and schedule across unseen plans | 129 | 1,242 |
| Decisive two-turn comparisons | 242 | 1,502 |
| Distinct scenes contributing those comparisons | 115 | 544 |

Retire the original [one-tic flip proposal](moonshot.md) for this scenario. Waiting sometimes removes or creates an escape but never switched the only winner directly. In Doom, on 31 of 33 R2/R8 flips, starting R8 with momentum and R2 against it would solve both decisions. Instead, match scenes with **identical** velocity, lead and menu and opposite answers. These require evidence beyond the three matching variables. Counts are pairs of decisions, with potential reuse of scenes across menus.

The sample is thin in Doom. Only 242 of 3,200 two-turn decisions distinguish the options. Even with perfect hindsight one could improve overall two-turn survival from 49.7% with a coin to 53.4%. A lookup table given true motion, lead, schedule and the majority winning side **from test labels** can get 82.6% decisive accuracy. The balanced score limits such a rule to 50%. [Doom counts](../plans/doom_support.json) · [Catch counts](../plans/catch_support.json)

### 07 and 08 · Compare the same policies in two worlds

Each cell is accuracy among decisive two-turn decisions on fresh test seeds. Bold marks the primary baseline. The balanced columns weight the two winning sides equally inside each matched stratum. A stratum with only one winning side contributes zero balanced weight.

| Training or input | Doom | Balanced | Catch | Balanced |
|---|---:|---:|---:|---:|
| **Direct, history and plan** | **93.8%** | **87.5%** | **79.8%** | **80.6%** |
| + latent prediction | 90.1% | 74.0% | 60.1% | 60.4% |
| + shuffled latent prediction | 90.9% | 78.4% | 61.5% | 62.6% |
| + pixel prediction | 92.1% | 79.2% | 69.1% | 69.6% |
| Last frame and plan | 89.7% | 84.5% | 54.5% | 54.1% |
| History and initial side only | 61.2% | 45.2% | 60.9% | 60.0% |
| Plan only | 57.9% | 50.0% | 50.1% | 50.0% |

- **Doom.** Latent prediction got 218/242 versus 227/242 direct. Change −3.7 percentage points, paired 95% interval [−7.8, +0.8]. The two models solved 25 and 34 of 42 matched pairs respectively. Across the individual fits the differences were −5, +3 and −7 correct decisions. Six test histories exactly matched training inputs. Removing them leaves 240 decisive cases and accuracies of 90.4% versus 93.8%. No exact matches to the training history fingerprints from 01.
- **Catch.** Latent prediction got 903/1,502 versus 1,198/1,502 direct. Change −19.6 points [−22.6, −16.5]. It solved both members in 227/626 pairs versus 410/626 direct. Individual fits lost 280, 197 and 294 decisions. There were no exact input matches. A single frame is close to chance. The ordered history carries a useful visual cue about the target's motion.
- **Shuffled target control.** Correct scene pairing changed the latent score relative to shuffled by −0.8 points [−3.4, +1.8] in Doom and −1.4 [−3.4, +0.7] in Catch. Neither establishes a benefit. The shuffle preserves menu, side and the future's own availability mask.
- **Timing is a different task.** In Doom, ranking H/W option changes by their predicted probability shift yielded average precision of 0.280 direct, 0.331 latent and 0.386 pixels versus 0.174 timing only and 0.136 constant. In Catch the corresponding numbers are 0.141, 0.122, 0.096, 0.172 and 0.056. This exploratory timing result does not replicate.

The auxiliary comparison concerns training signals for a shared policy bottleneck. The direct policy can learn implicit dynamics. The test does not compare a search planner with a reactive policy. Both have full access to the candidates, and the longer-term outcomes are supervised for every training plan. A 4- and 8-tic forecast can emphasize information irrelevant to the final outcome. Only three initialization seeds were used. Intervals condition on those fits, resampling scenes with all their menus together.

**Decision.** Neither domain clears the positive threshold. Follow the large Catch failure into [Experiment 09](reversals.md). Does the penalty persist across the entire schedule grid, and does it require a prediction target?

### Reproduce

| Files | Doom | Catch |
|---|---|---|
| All forks and frame availability | [labels](../plans/doom_forks.csv) | [labels](../plans/catch_forks.csv) |
| Test logits by seed, menu, model, initialization and side | [scores](../plans/doom_scores.csv) | [scores](../plans/catch_scores.csv) |
| Accuracy, matched pairs and survival | [metrics](../plans/doom_metrics.csv) | [metrics](../plans/catch_metrics.csv) |
| Paired bootstrap differences | [intervals](../plans/doom_intervals.csv) | [intervals](../plans/catch_intervals.csv) |
| Detecting changes after one tic | [average precision](../plans/doom_timing.csv) | [average precision](../plans/catch_timing.csv) |

[Data collection](../plan_data.py) recorded 38,400 branches per task. In Doom 2,593 of 76,800 follow-up frames were unavailable due to death. The auxiliary loss masks them and retains all survival labels. [Catch](../plan_catch.py) renders all frames. Inputs are grayscale, with exact overlap flags computed from the pooled RGB arrays before conversion. The `fresh` metrics exclude input matches to this fit set or original training. Similar scenes can recur.

Install [dependencies](../README.md#reproduce), then run from the project root. The final command alone recomputes tables from committed scores.

```sh
python plan_data.py
python plan_catch.py
python plan_train.py
python plan_eval.py
```

[Training](../plan_train.py) runs the three initializations in separate single-thread processes. [Evaluation](../plan_eval.py) assigns half credit for ties. Accuracy and survival count decisions, matched success counts pairs. Reported fractions pool decisions across menus. Repeated scenes remain in one split.
