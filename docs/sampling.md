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

## Results

**Draw fresh schedules independently for each scene.** On these eight comparisons this captures nearly all the precision benefit of coordinating the whole benchmark. Balanced rotation missed its 5% incremental improvement requirement. The [decision rule was committed before computation](https://github.com/mcrimi/doomed/blob/4511181/docs/sampling.md).

| Four schedules per scene | Mean RMSE, percentage points | Wrong verdict | False winner | Missed winner |
|---|---:|---:|---:|---:|
| U · Fixed uniform | 0.7468 | 17.770% | 17.249% | 0.521% |
| S · Fixed stratified | 0.6603 | 15.640% | 15.207% | 0.432% |
| I · Independent stratified | 0.2368 | 4.811% | 4.807% | 0.004% |
| R · Balanced rotation | 0.2357 | 4.726% | 4.724% | 0.002% |

All methods used 3,200 of the 28,800 scene-schedule combinations per task. RMSE is exact for each design. The last two rows use Monte Carlo estimates for verdict frequencies. No winner-to-winner reversals occurred in enumeration or simulation. Always declaring a tie would get three of eight comparisons wrong (37.5%). Five full-grid comparisons were practical ties, three favored direct and none favored the forecast. The archive therefore does not test recognition of a real forecast win under this threshold.

### Did balancing earn its cost?

| Rotation versus | RMSE reduction | Required | Upper bound on extra wrong verdicts, points | Result |
|---|---:|---:|---:|---|
| Fixed uniform | 68.43% | 25% | −11.85 | Pass |
| Fixed stratified | 64.30% | 25% | −9.72 | Pass |
| Independent stratified | **0.46%** | **5%** | +1.60 | Fail on precision |

The simultaneous upper bounds clear the two-point safety criterion. Their uncertainty concerns only Monte Carlo sampling of panels. The small estimated difference in mistake rates between I and R does not establish a real advantage for either design. Using a fresh draw for each scene prevents one unusually favorable schedule from being repeated in all 800 scenes. Coordinating the remaining variation in schedule counts changes little here.

### Where the cheaper test fails

In Catch with expanded training coverage, the projected model trails direct by **0.396 points** on the full grid. That falls just inside the practical tie band. Independent sampling incorrectly declared a winner in 34.0% of draws for this contrast, compared with 1.88% or less in each of the other seven. Even balanced rotation got this case wrong in 33.4% of draws. A lab that needs to resolve a close call should use the full grid when available.

| Task and training coverage | Challenger | Full success gap, points | Wrong with fixed stratified | Wrong with independent |
|---|---|---:|---:|---:|
| Doom, original | latent | +0.174 | 27.57% | 1.18% |
| Doom, original | projection | +0.142 | 9.40% | 0.19% |
| Doom, expanded | latent | +0.160 | 23.52% | 1.20% |
| Doom, expanded | projection | +0.226 | 20.23% | 1.88% |
| Catch, original | latent | -3.198 | 0.03% | 0.00% |
| Catch, original | projection | -1.642 | 3.43% | 0.03% |
| Catch, expanded | latent | -2.802 | 0.00% | 0.00% |
| Catch, expanded | projection | -0.396 | 40.94% | 34.02% |

### Reproduction and exact variance

Run `python sampling.py` and `python -m unittest test_sampling` from the repo root with NumPy 2.3.5 installed. No simulator or training step is required. [Code](../sampling.py) · [Tests](../test_sampling.py) · [Per-cell results](../plans/sampling.csv) · [Aggregate decision](../plans/sampling.json).

For one contrast, let each entry be twice the challenger’s outcome credit minus twice direct’s. Each design is unbiased for the full-grid mean after scaling by 50 to percentage points. Compute the variance of the sampled **total** in these integer units, then multiply its square root by 50/3,200.

- For U, take the population variance across the 36 schedule totals and multiply by 4 × 32/35 for sampling without replacement.
- For S, sum the four within-group population variances of schedule totals. Call the result F.
- For I, sum the within-group population variances for each scene separately. Call the result D.
- For R, two distinct scenes in a group share a schedule with probability p = (8 × 89 × 88 + 88 × 87)/(800 × 799). Otherwise all ordered distinct assignments are equally likely. Thus each off-diagonal covariance is (9p − 1)/8 times its fixed-panel value. Total variance equals D + (9p − 1)(F − D)/8.

Tests compare with exhaustive assignment on small grids, confirm every full-grid gap against 09, and check exact RMSE against enumeration or simulation. The coordinated design fails its adoption rule. This closes the approved pilot. No further funding was sought or authorized.
