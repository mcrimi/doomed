# 10 · How should we spend four trials per scene?

## Decision before analysis

The [previous series](reversals.md) closed with no repeatable advantage for auxiliary prediction. Three AI reviewers covering statistics, model dynamics and research strategy rejected further training and an initial proposal for a third task. They unanimously approved only this retrospective evaluation pilot. The budget is ten CPU minutes for computations on published matrices, no new model fits, environments, paid services or follow-on work. The previous results were visible when choosing the question. This is a design audit on known data.

**Decision.** At four schedules per scene, is it worth coordinating which ones each scene gets? The strongest alternative draws its own stratified sample for every scene, so rotation must earn its extra complexity.

### Fixed target

Use the [09 archive at 563016e](https://github.com/mcrimi/doomed/tree/563016e/plans). For each of Doom and Catch, each of original and expanded training coverage, and each of latent and projected latent versus direct, take exactly the two published three-fit ensembles. Average their signed margins across initializations before choosing. Each success scores one and a tied margin earns the mean outcome of both directions.

The reference gap is the exact difference in average success over **all** 800 × 36 scene-schedule cells, including cases where the choice does not matter. This differs from 09's accuracy conditional on a unique winner. Retain all eight contrasts without filtering. The reference answers which fitted policy performs better on this archive. Neither the scenes nor the training fits are random variables in this question.

### Four equal budgets

Each design evaluates the same 3,200 cells per comparison, one ninth of the grid. Use the same schedules for both policies. Order the 36 schedules by time between turns, breaking ties by first and then second turn. Split the ordered list into four consecutive groups of nine.

- **U · Fixed uniform.** Choose four distinct schedules uniformly once and reuse them for every scene. Enumerate all 58,905 choices.
- **S · Fixed stratified.** Choose one uniformly per group once and reuse them. Enumerate all 6,561 choices.
- **I · Independent stratified.** Draw one uniformly per group independently for each scene.
- **R · Balanced rotation.** For each group independently, uniformly shuffle its nine schedules and cycle them across an independently uniformly permuted list of scenes. Eight schedules in the group appear 89 times each and one appears 88 times. Randomize each group and each draw afresh.

### Scoring and stopping

Primary measure is the arithmetic mean of the eight design-specific root mean squared errors (RMSE) of estimated success gaps in percentage points. Compute these exactly, using the sampling covariance for I and R. Audit against simulated RMSE. For I and R use 20,000 independent draws each, NumPy PCG64 seeds 2029 and 2030 respectively, sharing each panel across all eight comparisons.

Classify the reference and the estimate using the same rule. Above +0.50 percentage points favors the challenger, below −0.50 favors direct, otherwise declare a practical tie. The boundary is inclusive. This tolerance represents one additional success in 200 opportunities. Charge one for any wrong category including reversing a winner, calling a true winner a tie or calling a winner on a practical tie. Publish each type, the always-tie comparator and all eight cells. No abstentions.

Adopt R only if mean RMSE falls by at least 25% relative to **each** of U and S and by at least 5% relative to I, and the upper bound on the mean classification error increase versus each competitor is at most two percentage points. Otherwise the decision is no adoption. Use simultaneous one-sided 99% Hoeffding bounds across the three decision comparisons (union bound, each tail 0.01/3). Each independent draw contributes one average loss in [0,1] across eight related cells. R minus I has two independent sources of simulation error. Fixed panels are exact. No population or retraining uncertainty claims. Stop after the audit regardless of outcome.
