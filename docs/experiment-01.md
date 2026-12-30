# 01 · Do better imagined futures save more players?

**Question.** Does emphasizing the difference between two possible futures help a model choose the better action? The comparison of interest is Paired JEPA vs Action JEPA. Both use identical pairs of frames, actions, minibatches, initialization seeds and training budgets. Both must beat a linear baseline given one frame to justify their cost on this task.

## Data

Use ViZDoom 1.3.4 and its included Take Cover configuration. Let T be the death tic under a given policy. Start the intervention at T−7, the median latest successful lead in the [pilot](../PILOT.md). Each observation is the exact sum over each 4×4 RGB tile divided by 4,080. The history contains three 40×30 observations separated by two tics, ending at the intervention. The learner receives no engine state, timestamp, health, outcome or seed during inference.

Replay an identical seeded prefix, verify matching histories, then hold left or right. The target for representation learning is the image four tics after the fork. For downstream supervision and evaluation the engine records whether the player is alive at T+35. A short visual forecast is asked to support a longer decision. Matching prefixes is a check on replay consistency. It does not mean different actions consume future random draws identically.

| Use | Engine seeds | Episodes | Complete visual pairs | Exactly one rescue in test |
|---|---|---:|---:|---:|
| Train, standing still | 512–1535 | 1,024 | 1,023 | — |
| Test, standing still | 1536–1791 | 256 | 255 | 175 |
| Test, alternating every 12 tics | 1536–1791 | 256 | 251 | 203 |

A visual pair is complete if both players are alive at +4. Incomplete pairs contribute to supervised direction learning and decision evaluation only. Excluding them from matching can favor easier cases. The two policies share engine seeds but visit different situations and may die at different times. Their decisive subsets also differ.

## Fitting

- The linear models regress right survival minus left survival on the difference between each frame's left half and its mirrored right half. The intercept is zero. This bakes in a useful symmetry. The history baseline concatenates the three such differences.
- The learned predictors use a shared frame encoder with 64 hidden units and 32 outputs. A two-layer predictor sees three concatenated embeddings and a two-way action code. Blind JEPA receives zeroes instead of the action. The pixel model adds a linear RGB decoder and minimizes pixel MSE. It has extra parameters.
- The JEPA variants minimize squared error to the encoded future frame using an exponential moving average target encoder (0.98 retention). To discourage collapse, the online encoder has a per-coordinate standard deviation floor penalty of 0.5 and an off-diagonal covariance penalty with weight 0.05. The recorded feature spreads help detect global collapse. They cannot rule out redundant dimensions.
- Paired JEPA adds the MSE between predicted and target right-minus-left differences, weight 1. This reweights errors in the change between sibling futures. [Do-JEPA](https://arxiv.org/abs/2609.37378) studies a related effect loss with additional objectives. This small ablation makes no claim to reproduce that full method. See [the derivation and proposed timing test](moonshot.md).
- Each model trains with AdamW, learning rate 0.001, weight decay 0.01, batches of 64, 24 epochs. Initialization seeds are 17, 29 and 43. There is no checkpoint selection. Only the training context frames set the centering vector.
- Freeze each predictor. Fit one shared ridge readout with an intercept to predict survival from either branch's **predicted** features, using 2,048 labeled outcomes. All ridge penalties are 1. Average the three fits' scores before choosing a direction. These are ranking scores. We did not calibrate probabilities.

## Results

| Method | Decisive, idle | Decisive, moving | Scene matching, idle | Scene matching, moving |
|---|---:|---:|---:|---:|
| Single frame | 98.9% | 72.9% | — | — |
| Direct history | 96.6% | 65.5% | — | — |
| Pixels | 90.3% | 66.0% | 96.7% | 66.5% |
| Blind JEPA | 50.0% | 50.0% | 50.0% | 50.0% |
| Action JEPA | 94.3% | 70.9% | 96.5% | 70.1% |
| Paired JEPA | 92.6% | 70.0% | 96.7% | 68.8% |

For each pair of test scenes, compare the summed squared error when matching predicted right-minus-left changes to their own targets vs exchanging the targets. Average the fraction correctly matched over the three trained models. A constant predicted effect scores 50%. A camera-motion cue could score well, too. The pixel model and JEPA use different target spaces, so their matching scores are diagnostic. Blind JEPA ties by construction. No evidence of learned action sensitivity can come from its decision score alone.

The paired penalty changed decisive accuracy by −1.7 percentage points at rest (95% interval −4.6 to +1.1) and −1.0 while moving (−5.9 to +3.9). Neither comparison resolves an advantage. Single frame minus Action JEPA was +4.6 points at rest (+0.6 to +8.6) and +2.0 in motion (−4.0 to +7.6). These are exploratory comparisons. Intervals use 4,096 paired bootstrap draws of whole engine seeds, conditional on the fitted models, with no adjustment for multiple comparisons. [Raw scores](../results.json) include per-fit measurements, conditional and overall rates, and differences relative to Action JEPA.

**Overlap check.** Seed separation still left two idle histories (1645, 1774) with byte-identical pooled RGB histories in training. Only 1645 was decisive. On the other 174 decisive idle cases the one-frame model got 172 right, Action JEPA 164. No moving histories matched. Run [audit.py](../audit.py) to inspect every method.

This test gives the decision time away. [Experiment 02](override.md) removes that information. The strongest remaining confound is the linear model's hand-designed symmetry. Compare a model trained with mirrored, action-swapped pairs against the same architecture without that augmentation on fresh seeds before attributing the gap to representation learning.
