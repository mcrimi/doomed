# 04 · Does the model see momentum?

[Results and heatmap](#what-happened) · [Probe results](#what-the-frozen-representations-contain) · [Reproduce](#reproduce-and-inspect)

## Protocol before scoring

[Experiment 03](transfer.md) found nearly chance-level decisions for moving players facing faster projectiles. Player position, direction of motion and shot timing varied together. Here we vary signed lateral velocity at the same location, then ask what information a simple linear decoder can extract from the frozen network. Decodability alone cannot show that the controller uses a feature.

### Factorial experiment

- Use the original Take Cover room. Cross speeds 7, 9, 10 (training speed), 13 and 16 with player velocities −4 through +4 in steps of one map unit per tic. Positive y is left. For each speed and seed, find T, the first health loss or death of a player standing still. Use the first hit so no earlier damage or knockback is needed to set up the decision. This differs from the death clock in 03.
- In the 12 tics ending at the decision give analog strafe inputs proportional to the requested velocity. Four blocks of 4, 3, 4 and 1 tics cancel displacement while building momentum. Verify position within 0.01 units of (−416,384) and velocity within 0.001 of the target. Verify horizontal shot speed and matching histories for replayed branches. Actors can fire additional shots while the player moves. Compare the reference threat across velocities. Report any failures.
- Use 160 matched seeds 2304–2463 in every cell. Decide at T−7. Score holding left or right for 42 tics through T+35. Measure survival over all 160, the ceiling if the better move were known and accuracy when exactly one direction survives. Use the same six frozen rules from 03, including all three fits per neural ensemble. No alarm, refitting or threshold changes. Ties get half credit on decisive forks.
- Primary comparison for Action JEPA and the single-frame rule is the change in decisive accuracy from rest to |v| = 4 at speeds 10 and 13, pooling signs. Bootstrap whole seeds together for 95% intervals with 4,096 draws. Also check both members of matched ±v pairs where the winning side reverses. Report sparse denominators, overlap with training histories, and controls that always follow momentum or always reverse it.

### What can a probe read?

- Use separate seeds 2464–2563 to fit linear probes and 2564–2643 to evaluate. Cycle the lead through 4, 6, 8, 10 and 12 tics by seed, identical across cells. Fit at speeds 7, 10 and 16 only. Report new seeds at those speeds separately from new seeds at omitted speeds 9 and 13. No seed, speed, position, velocity, lead or game-state labels enter the visual models. Only the diagnostic regressions see the labels in fitting.
- Target the shot threatening the stationary player. At T−1 select the incoming projectile closest to the player's center after one more velocity step. Track that actor back to the fork. Measure relative velocity as projectile minus player velocity along x and y. Also measure player y velocity alone. Time to collision is the number of tics to the first actual health loss or death if controls are released at the fork, with engine friction and other projectiles active. Count misses through 20 tics separately. Fit and score time only on observed hits. The first damaging projectile can differ from the reference. Do not turn censored times into exact hits.
- Compare the last frame embedding, the three concatenated frame embeddings and the two predicted branch representations before pixel decoding. Evaluate each frozen fit, plus matched untrained features. Standardize features on probe-fit cases, fit ridge with intercept and penalty 1, and report mean per-fit R² and absolute error, a constant training-mean reference and a shuffled-label check. Include a control for reading relative y velocity beyond player motion alone. These are linear accessibility tests on this distribution.
- Stop for replay inconsistency or invalid kinematics. Preserve seeds and settings through technical repairs. Use old seeds for calibration only. Keep the raw numerical records, check reruns and document departures.

### Exploratory follow-up specified after the main results

The initial sweep showed that continuing in the current direction wins all decisive forks at |v| = 4. The probes recovered a large share of player velocity variance in the separate test. Before applying any probe to the 160 decision seeds, fix the following check. Use the same Action JEPA history ridge probes from the specified fit split. Predict player y velocity on all decision histories, average three predictions, and pick the direction of that sign (tie on zero). Compare to the existing controller on the exact same matched ±4 pairs, including whether it chose both correctly. Report all speeds and magnitudes including rest. This rule uses a physics label and a direction heuristic selected after looking at decisions. It is a diagnostic of accessible information, not a competing zero-shot controller. Report exact shared inputs with the probe fit set.

## What happened

**The model had enough information to tell which way the player was moving. Its dodge often went the wrong way.** The [original plan](https://github.com/mcrimi/doomed/blob/9cc11c8/docs/velocity.md) preceded scoring. The [follow-up plan](https://github.com/mcrimi/doomed/blob/753654f/docs/velocity.md) came after the main sweep and probe results.

Take seed 2304 at shot speed 10. The player reaches the same spot seven tics before the first hit on an idle player. The incoming shot has the same position and velocity in all three runs.

| Player velocity | Only escape | Action JEPA chose | Velocity decoded from history |
|---|---|---|---:|
| −4, moving right | Right | Left | −4.64 |
| 0, stationary | Neither move works | Left | −0.12 |
| +4, moving left | Left | Left | +4.74 |

This is the first seed in [the decision file](../velocity/choices.csv). The last column comes from the [exploratory readout](../velocity/decoded.csv). The numbers are map units per tic. Positive is left.

### The sweep

![Correct dodge rates by signed player velocity and projectile speed for Action JEPA](velocity.png)

Download [the repository](https://github.com/mcrimi/doomed/archive/refs/heads/main.zip), open **doomed.html** and choose **Motion** to change models, switch to survival or inspect a cell. Each cell contains 160 seeds, with 14,400 simulated left and right outcomes across the grid. For accuracy, only one-survivor cases count. The set of such cases changes with velocity.

| Frozen controller | Shot speed | From rest | At ±4 combined | Change in percentage points, 95% interval |
|---|---:|---:|---:|---:|
| Action JEPA | 10 | 52/52 | 71/179 | −60.3 [−65.6, −55.1] |
| Action JEPA | 13 | 52/52 | 74/181 | −59.1 [−64.1, −54.5] |
| Single frame | 10 | 52/52 | 95/179 | −46.9 [−48.6, −44.9] |
| Single frame | 13 | 52/52 | 95/181 | −47.5 [−49.0, −45.7] |

[All cells](../velocity/heatmap.csv) · [All contrasts](../velocity/contrasts.csv). The intervals resample matched seeds while holding the trained networks fixed. At speed 16 from rest both moves worked 80 times and neither worked 80 times. Survival is 50%. Accuracy is undefined, shown with a dash. I fixed the empty-denominator calculation without replacing any trials.

Pooling shot speeds, Action JEPA got **206/206** decisive cases from rest and **365/903** at ±4. At ±4 it survived 1,062/1,600 total cases. Single frame survived 1,170. Continuing in the true direction of motion survived all 1,600. The drop is already present at the training projectile speed. The controller was trained on stationary starts.

### Hold the shot fixed and reverse the player

At ±4, **426 seed and shot-speed pairs** had opposite unique escapes. The controller needed to switch sides. It kept the same choice in 316 pairs, switched the wrong way in 109 and got both right in **one**. At speed 10 alone it got 1/84 pairs right. These pairs come from 160 seeds, so the 426 pairs are dependent. [Reversal counts at every magnitude](../velocity/reversals.csv).

The follow-up used a supervised estimate of player velocity. For each history I averaged the three ridge predictions, then followed the sign. I added the same rule on random features as a control. No decision history exactly matched a probe fit history.

| Rule | Rest | ±1 | ±2 | ±3 | ±4 | Both right on reversing ±4 pairs |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Action JEPA | 206 | 449 | 346 | 343 | 365 | 1 |
| Follow measured velocity | 103 | 412 | 568 | 661 | 903 | 426 |
| Follow decoded JEPA velocity | 120 | 405 | 568 | 661 | 903 | 426 |
| Follow decoded random features | 77 | 375 | 567 | 659 | 901 | 426 |
| **Denominator** | **206** | **515** | **568** | **661** | **903** | **426** |

The first five columns count correct decisions with one possible escape. Following measured velocity ties at zero. [Exploratory cells](../velocity/decoded_heatmap.csv) · [Contrasts](../velocity/decoded_contrasts.csv) · [Reversals](../velocity/decoded_reversals.csv).

The sign rule was chosen after seeing outcomes and requires extra supervision. At low speed the controller beats it. The random encoder result makes it hard to credit JEPA training for the availability of this cue. This test cannot locate the failure in the transition model or the original scoring rule.

### What the frozen representations contain

I fit ridge regressions on 2,700 histories at projectile speeds 7, 10 and 16. The other 1,800 histories from those seeds were set aside. Both test groups use the same 80 fresh seeds. “Held out” here refers to the probe. The frozen visual models originally trained only at speed 10.

| Target | History R² at 7, 10, 16 | History R² at 9, 13 | MAE at 7, 10, 16 | MAE at 9, 13 | Random history R² at 9, 13 |
|---|---:|---:|---:|---:|---:|
| Player lateral velocity | 0.904 | 0.914 | 0.585 | 0.547 | 0.820 |
| Relative lateral velocity | 0.806 | 0.822 | 1.723 | 1.542 | 0.814 |
| Relative forward velocity | 0.633 | −0.160 | 1.571 | 1.603 | −0.087 |
| Relative speed, magnitude | 0.626 | −0.141 | 1.767 | 1.814 | −0.085 |
| Time to collision | 0.594 | 0.625 | 1.508 | 1.440 | 0.518 |

The first four numeric columns use Action JEPA's three-frame history. Scores average the per-fit metrics across initializations 17, 29 and 43. MAE is mean absolute error in units per tic for velocity and in tics for time. [Per-fit metrics and controls](../velocity/probes.csv) · [Test predictions](../velocity/readouts.csv) · [Engine labels](../velocity/targets.csv) · [Counts](../velocity/support.json).

- **Lateral motion.** On held-out speeds, a single final embedding gives player velocity R² of 0.002. History gives 0.914 and the two predicted futures give 0.817. Regressing relative lateral velocity on measured player velocity alone gets 0.228. History gets 0.822, close to the random encoder's 0.814. A separate probe for projectile lateral velocity alone gets 0.807. Average shuffled-label R² is negative for every target.
- **Closing motion.** Relative x velocity has a smaller spread on speeds 9 and 13 (standard deviation 1.96 versus 3.46). Absolute error barely changes. Negative R² means the regression has greater squared error than a constant equal to the test mean. The probe does poorly at distinguishing closing velocities within this narrower range.
- **Time to collision.** The probe estimates first damage while coasting within 1.44 tics on average, about 41 ms at 35 tics per second. The training-mean baseline misses by 2.70 tics. Of 2,700 fit, 2,160 familiar-speed test and 1,440 held-out-speed test histories, respectively 2,532, 2,021 and 1,359 had a hit within 20 tics. Cases with no hit have blank labels and are excluded only from the time regression. This result is conditional on a hit. Distance, apparent size or shot angle could help predict time without an accurate forward-speed estimate.

### Checks and limitations

- All 15,300 prefixes passed. The largest lateral position error was 0.00107 map units and velocity error was 0.000138 units per tic. At requested velocity v the analog commands were 8v for four tics, −5v for three, −11v for four and −5v for one. Analog −24 and +24 reproduce the original full left and right endpoints on calibration seed 1. The visual inputs are pooled frames at decision time minus four, minus two and zero tics.
- For each seed and speed I projected the reference shot backward from one tic before the idle hit. I checked its position and velocity within 0.01 at every fork. This matches a trajectory, without identifying the exact damaging actor. Other shots and the player's recent camera motion can change. First damage after release may come from a different shot. Changing speed also changes the decision time relative to launch.
- Two of the 7,200 decision histories matched original training histories exactly, both at rest and speed 10. Excluding them leaves both primary models at 50/50 there. No probe histories matched original training histories. Eighteen familiar-speed test histories and zero held-out-speed histories matched a probe-fit history. The `unique_*` fields exclude those matches. These checks cannot rule out similar images.
- The sweep uses one room, one acceleration pattern per velocity and a known warning time. The probes could recognize the maneuver itself. A useful next test would hold position, velocity and shot fixed while changing how the player accelerated. Fit probes on one maneuver and test them on the other.

### Reproduce and inspect

Install [the pinned dependencies](../README.md#reproduce) and run from the repository root. [The snapshot](../transfer/frozen.npz) is checked against its parameter manifest. Only the new linear diagnostics see physics labels during fitting.

```sh
python motion.py
python motion_scores.py
python motion_probes.py
python motion_readout.py
python report.py
python -m unittest -v
```

[Collection](../motion.py) uses four workers and recreates two local intermediates, `velocity/views.npz` and `velocity/forks.csv`. [Scoring](../motion_scores.py) records the two survival indicators and each choice (L, R or = for a tie). [Probing](../motion_probes.py) uses the final 32 features, concatenated history of 96 or both predicted branches of 64 total. For the pixel predictor I took the features before its image decoder. [The sign diagnostic](../motion_readout.py) refits the same regressions on the same probe-fit rows. Join records on `seed, speed, v`. The `hit` column is the idle reference tic. The `ttc` column is elapsed time after releasing controls.

A separate clean run reproduced every CSV and the support JSON byte for byte on the same CPU environment. [Tests](../test_motion.py) include command equivalence, shot matching, table reconstruction, missing collisions, split integrity and training-only normalization.
