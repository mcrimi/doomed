# 06–08 · When does predicting a future help?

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
