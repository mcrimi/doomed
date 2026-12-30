# 03 · Change the room, change the speed

## Protocol before evaluation

Can the screen-based baseline and the world models from [01](experiment-01.md) and [02](override.md) still help when the room constrains a dodge or projectiles arrive sooner? We expect the one-frame rule to be vulnerable to scenery and the shared alarm to be vulnerable to timing. Both are hypotheses.

Use one 2 × 2 factorial experiment in ViZDoom 1.3.4 Take Cover. Alter the installed scenario in a temporary directory. Use the stock scenario directly for control. No new assets or changes to the encounter script.

| Condition | Back wall at x = −448 | Horizontal projectile speed |
|---|---|---:|
| Original | y = 0…768 | 10 |
| Taper | y = 256…512 | 10 |
| Fast | y = 0…768 | 13 |
| Both | y = 256…512 | 13 |

Taper moves only two vertices and rebuilds the geometry index. The walls flare to original width at x = 0, preserving the firing area. Fast changes only the projectile class speed via inheritance. Verify sector coordinates, spawns, pre-launch views, first projectile velocity and travel limits on previously used seeds. Same seeds couple the starting conditions. Events can diverge after the intervention. Geometry changes both the view and collision constraints.

**Freeze.** Reuse the existing 12 predictor checkpoints, their 12 readouts and original input mean. Experiment 02 did not save its alarm or two linear coefficient arrays. Materialize those once from the original inputs and fixed closed-form recipes, verify against the recorded predictions and alarms, and lock before evaluating. No optimizer, new labels, model selection, recalibration or threshold changes on transfer data. Record parameter fingerprints.

**Sample.** Use all 256 seeds 2048–2303 once in each condition and policy (idle and alternating every 12 tics). Keep every branch of a seed together. Run both protocols on those same episodes. Stop on unexpected replay drift, missing death by 1,050 tics, or incompatible engine behavior. Resolve technical issues before publishing and report any departures.

1. Primary test, repeated from 02. Measure survival through tic 175 with one 35-tic intervention when the shared alarm first fires. Report all episodes, including no alarm. The primary contrast for each change is the difference in survival from original on moving episodes for the single-frame and Action JEPA controllers. Show the no-intervention result, gain over that result, and best of the two moves at the alarm, since the game itself can get harder. Include all six rules and both policies.
2. Diagnostic, repeated from 01. Give every model the same seven-tic warning before that condition's own death, score at original death plus 35 tics. Report correct direction when exactly one move works, the number of such cases, and survival across all cases. Compare original and altered scenes on the subset where the same single move wins in both. This changes the population and cannot isolate a physical cause by itself. Check for exact training history overlap.
3. For the combined condition also report the interaction (both − taper − fast + original). Use 4,096 paired percentile bootstrap resamples by engine seed for 95% intervals on survival changes. Scores tied across directions earn the expected survival of a fair coin. Intervals are conditional on these fitted models, without correction for multiple exploratory comparisons.

This tests one geometry, one speed increase and one scenario. Any generalization claim is limited to these settings.

## Outcome

[Protocol commit](https://github.com/mcrimi/doomed/blob/981d262/docs/transfer.md) · [Decision records](../transfer/trials.csv) · [Counts and intervals](../transfer/summary.json) · [Reader](../doomed.html#transfer)

**Faster shots broke the direction rule for moving players.** In the original room with faster shots, there were 94 episodes where exactly one direction worked at the alarm. The single-frame model and Action JEPA each got 47 right. They disagreed on 14 of the 94. A fair coin would give the same expected score.

An example is seed 2106 with a moving player. At normal speed the alarm went off at tic 115. Without help the player died at 122. At higher speed the alarm went off at 105 and death came at 114. Left was the only escape both times. All five models that picked a direction switched from left to right. This example was selected after scoring to illustrate a shared error.

![Moving players, 256 episodes per condition](transfer.png)

### Five-second test, moving player

Each number counts survivors out of 256. The same alarm watches all six controllers. It can fire once. A tie splits the credit. The best side row is the ceiling at that alarm, with no ability to delay, abstain or choose another maneuver.

| Controller | Original | Taper | Fast | Both |
|---|---:|---:|---:|---:|
| No intervention | 101 | 101 | 81 | 81 |
| Single frame | 223 | 208 | 160 | 144 |
| Direct history | 220 | 206 | 150 | 136 |
| Pixels | 214 | 199 | 159 | 146 |
| Blind JEPA | 196 | 179.5 | 160 | 142.5 |
| Action JEPA | 218 | 200 | 160 | 140 |
| Paired JEPA | 216 | 200 | 163 | 142 |
| Best side at alarm | 244 | 228 | 207 | 186 |
| Alarm fired | 235 | 234 | 236 | 236 |

Differences in survival from the original condition are in percentage points. Brackets give paired 95% intervals. The last row tests whether the combined loss differs from the sum of the two individual losses.

| Contrast | Single frame | Action JEPA |
|---|---:|---:|
| Taper | −5.9 [−9.4, −2.3] | −7.0 [−10.5, −3.9] |
| Fast | −24.6 [−31.6, −17.6] | −22.7 [−30.1, −14.8] |
| Both | −30.9 [−38.3, −23.4] | −30.5 [−37.7, −22.7] |
| Interaction | −0.4 [−5.7, +5.1] | −0.8 [−6.3, +4.7] |

**Separate the opportunity from the choice.** In the tapered room the best available side at the alarm lost 16 survivors. Action JEPA lost 18. Its gap to that ceiling grew from 26 to 28. The single-frame model's gap shrank from 21 to 20. Most of this drop was already present before asking either rule to pick the direction. The ceiling depends on both alarm timing and the room.

With fast shots the ceiling fell by 37 and the gap to Action JEPA widened by 21, accounting for its 58 lost survivors. The game itself also became harder. Even after subtracting survival without intervention in each condition, the gain from using Action JEPA fell by 14.8 points [−23.8, −5.9]. The single-frame model lost 16.8 points of gain [−25.0, −8.6]. The interaction estimates are imprecise. They do not establish that the effects are additive.

### Five-second test, stationary player

| Controller | Original | Taper | Fast | Both |
|---|---:|---:|---:|---:|
| No intervention | 90 | 90 | 69 | 69 |
| Single frame | 250 | 246 | 134 | 106 |
| Direct history | 250 | 246 | 134 | 106 |
| Pixels | 214 | 197 | 132 | 106 |
| Blind JEPA | 196.5 | 187.5 | 131.5 | 107.5 |
| Action JEPA | 246 | 234 | 133 | 107 |
| Paired JEPA | 211 | 198 | 132 | 106 |
| Best side at alarm | 250 | 246 | 137 | 116 |
| Alarm fired | 236 | 236 | 242 | 242 |

With faster shots at rest, only 11 alarm decisions offered exactly one escape, down from 107. The best possible choice at the alarm fell from 250 to 137 survivors. Replacing the direction chooser alone could save at most four more players than Action JEPA in that cell.

### What if the model gets seven tics of warning?

This diagnostic bypasses the alarm. It also changes the action duration and scoring endpoint, so the difference between tests cannot be attributed entirely to timing. Here percentages are correct choices **among cases with one escape**. All-case survival, including misses by both moves, is in the [summary](../transfer/summary.json) under `warning`.

| Player | Condition | One escape | Single frame | Direct history | Pixels | Blind JEPA | Action JEPA | Paired JEPA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Moving | Original | 201 | 79.1% | 73.6% | 71.6% | 50% | 76.6% | 78.6% |
| Moving | Taper | 201 | 79.6% | 73.6% | 72.1% | 50% | 76.6% | 78.1% |
| Moving | Fast | 195 | 63.1% | 63.6% | 53.8% | 50% | 56.9% | 58.5% |
| Moving | Both | 195 | 61.5% | 62.6% | 56.4% | 50% | 59.0% | 60.0% |
| Idle | Original | 169 | 98.2% | 97.6% | 91.7% | 50% | 94.1% | 92.9% |
| Idle | Taper | 169 | 98.2% | 96.4% | 88.8% | 50% | 94.7% | 92.3% |
| Idle | Fast | 151 | 90.1% | 90.1% | 92.1% | 50% | 96.7% | 96.7% |
| Idle | Both | 151 | 90.7% | 90.7% | 90.7% | 50% | 96.7% | 95.4% |

**The strongest counterexample** is a stationary player with faster shots. Both action-conditioned JEPAs chose correctly in 146 of 151 decisive cases. The one-frame baseline got 136. Speed alone did not universally defeat these models.

When moving, 200 seeds retained the same single escape under the taper. Action JEPA got 153 of those right in either room. With fast shots only 45 seeds retained the same single escape, and its score fell from 37 to 31. The one-frame rule went from 37 to 28. Speed changes which physical situations are being compared. Conditioning on an unchanged winning side reduces the sample and does not hold the rendered state fixed.

### Integrity checks and limitations

- The fixed [parameter manifest](../transfer/parameters.json) was committed before running these seeds. The 12 installed checkpoints and 12 survival probes were loaded directly. The original alarm and two linear baselines had no saved arrays. We recovered the deterministic coefficients from the old training set once, checked all six models against 512 historical direction cases and 512 historical alarm episodes, and froze them. Transfer scoring reads the [inference snapshot](../transfer/frozen.npz) and never fits a model.
- [Engine checks](../rooms.py) on seed 1 observed the same initial spawns and first launch at tic 67 in all four configurations. Actual horizontal speed rounded to 10.0000 or 13.0000. After 65 tics holding left, player y was 751.977 in the rectangle and 545.375 in the taper at either speed. The speed change preserved the initial view. The geometry change altered it.
- The first collection stopped when packing two different array shapes for model scoring. We flattened each frame in the same RGB order. The full run and an independent rerun using the same seeds produced byte-identical CSV files. No cases were removed. This is a repeatability check, not a second sample.
- Two of the original idle warning histories matched the pooled training inputs byte for byte. Excluding both leaves single-frame accuracy at 98.2% and Action JEPA at 94.1% to the shown precision. No other setting had an exact match. New engine seeds do not ensure unique histories.
- No new map art, raw screenshots, game executable or WAD is distributed here. The compressed snapshot holds numeric inference parameters, normalization statistics and readouts. These results apply to the tested scenario, speed and frozen policies. The room kept its symmetry. A change to the alarm or another projectile speed could give a different ordering.

### Reproduce without training

From the root with [the dependencies installed](../README.md#reproduce), run the following. Only the first two commands require the engine. The CSV and summary are replaced in place.

```sh
python rooms.py
python shift.py
python shift_stats.py
python report.py
python -m unittest -v
```

[shift.py](../shift.py) uses four processes, checks the snapshot against the manifest, and reads only history fingerprints for the overlap check. [frozen.py](../frozen.py) is an optional provenance tool for the original run directory with its exact checkpoints. It is unnecessary for new evaluations.

In [trials.csv](../transfer/trials.csv), each row identifies the condition, policy, seed and test. Death is the original death tic. Tic is the decision time, blank if the alarm stayed silent. Base, left and right are survival indicators at the test endpoint. A silent alarm keeps both outcomes equal to base. L and R denote selected directions, = a tie. Blank choices mean no intervention. Overlap flags exact matches to the initial 1,024 training histories. The summary stores rates and intervals as fractions, counts as episodes, and paired differences vs the original condition with identical seed order.

**Next question.** With the five-second endpoint and 35-tic maneuver held fixed, sweep intervention times on new seeds. How much survival could a different alarm recover before changing a single direction model?
