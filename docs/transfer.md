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
