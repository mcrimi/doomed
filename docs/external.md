# 11 · Does changing the test panel help outside DOOMED?

## Protocol before fitting or scoring

The three AI reviewers (statistics, dynamics and research strategy) unanimously authorized this experiment only. [10](sampling.md) found large benefits to varying action schedules by scene, little extra benefit to globally balancing the selections, and substantial uncertainty close to a practical tie. We test whether changing the panel helps in two independent, externally designed benchmarks. The budgets are two CPU-hours and 2 GB of public downloads, with no paid inference. Stop after this test. No replacement task or tuned model if a result disappoints.

### Archive and estimand

- [MNIST-C](https://zenodo.org/records/3239543) as distributed by the [pinned mirror](https://huggingface.co/datasets/barkermrl/mnist-c/tree/ac8e5493caf159f4f717379cc7f434ad3c52e2f6). All 10,000 test digits crossed with all 15 nonidentity corruptions. Verify 28 × 28 arrays, common label vector in every file and exact identity alignment with clean Keras MNIST by row (or a single recovered image and label permutation allowing duplicate identical images). Identity is an audit only. Fit using all 60,000 official clean training examples.
- [XNLI](https://aclanthology.org/D18-1269/) from the public 1.0 release. All 5,010 test pairs crossed with 15 languages. Require exactly one of each language per pairID and consistent gold labels. Fit separately per language using only the 2,490 official dev pairs, no dev/test pairID overlap. Sort IDs and language codes. These are collections of language-specific classifiers, so language and trained weights vary together. This is a stress test of evaluation sampling, not zero-shot transfer.
- Fail a task if input alignment, completeness or disjoint split checks fail. Never discard an inconvenient case. Report both tasks separately, including failures. The reference is the exact overall accuracy difference between two fixed systems over the finite grid. Evaluate all three pairwise contrasts in model order (second minus first, third minus first, third minus second). Every row counts equally. No population or training uncertainty claims.

### Fixed systems

MNIST pixels in [0,1]. First, fit ridge classification on raw pixels (penalty 1, intercept). Second, train a 784 → 128 ReLU MLP. Third, train two successive 3 × 3 padded convolutions (16 then 32 channels), each followed by ReLU and 2 × 2 max pooling, then a linear classifier on the flattened outputs. Both neural fits use PyTorch seed 2029 reset per model, independent shuffle generator seed 2030, four epochs, batch 256, Adam at 0.001, cross entropy, no augmentation or checkpoint selection. Use argmax.

XNLI uses the raw sentence strings. Fit a character TF-IDF vocabulary on both dev sentence roles pooled per language (2–4 grams, lowercase, cap 30,000 features, sublinear term frequency, L2 normalized). Concatenate premise, hypothesis and their elementwise minimum. Use ComplementNB (alpha 1), logistic regression (C 1, L-BFGS, max 300 iterations) and LinearSVC (C 1, dual, seed 2029, max 5,000 iterations). Use predicted class. Only correctness indicators and input provenance are published. No language, corruption or model selection by observed difficulty.

### Fixed sampling designs and analysis

Use three of 15 columns per row, pairing the same cells across systems. Compare fixed uniform U (all 455 triples, reused over rows) and independent uniform I (a uniform distinct triple per row). For secondary designs sort column names lexicographically and assign consecutive columns cyclically to three strata of five, ensuring equal inclusion probabilities. Compare fixed stratified S (all 125 choices of one per group), independent stratified J (one random column per group per row), and balanced R (independently per group, each column repeated equally often and randomly allocated to rows).

Primary error is the arithmetic mean of three exact design RMSEs of the accuracy gap, in percentage points. For I sum the row-specific variances of sampling without replacement. For U, S, J and R use [10's design covariance](sampling.md#reproduction-and-exact-variance) and check against enumeration or simulation. Retain any zero RMSE. A zero mean U RMSE fails the replication threshold. As a negative control, independently shuffle column identities per row, shared across models, once per benchmark and recompute exact RMSEs. This removes systematic column identity while leaving the full gap and I's RMSE unchanged.

For I, J and R estimate verdict error over 20,000 independent panels per design per task with PCG64 seeds 1101, 1102, 1103 for digits and 1201, 1202, 1203 for language. Negative control seeds 1104 and 1204. Classify both the estimate and full reference using the same three categories. Gaps above +0.50 points favor the later system, below −0.50 favor the earlier one, otherwise a practical tie. All wrong calls cost one, including missed and false winners. Use the mean of the three losses per panel. Report simultaneous one-sided 99% Hoeffding upper bounds on error increases for I−U, J−S, R−S and R−J across both tasks (eight tails at 0.01/8 each). These cover only Monte Carlo error. Use two independent streams for R−J, one stochastic stream for each comparison to an exact baseline.

**Replication requires both tasks individually** to show at least a 25% reduction in mean RMSE for I versus U and an upper bound on the increase in verdict error of at most two points. Report absolute and relative differences and all six contrasts. Neither secondary designs nor negative controls can rescue a failed primary test.

## Amendment after input checks, before any model fit

**The joint replication fails the data requirement.** The official XNLI 1.0 test release disagrees on pair IDs 4219 and 4220. For 4219 Russian says contradiction and the other 14 languages say neutral. For 4220 Russian says neutral and the others say contradiction. Both JSONL and TSV agree on this discrepancy. No cause is assumed. All expected IDs exist. MNIST-C passed the full identity and label-order checks.

All three reviewers separately authorized scoring the full, unmodified XNLI release **as exploratory only** within the same cap. Preserve every row and every official language-specific label, with no repair or alternate dataset. Classifier, translation and label differences all enter that diagnostic. The original two-task decision remains failed regardless of results. MNIST-C alone is confirmatory. No changes to model, analysis, threshold or stopping rules.

## Implementation correction

After seeing the initial scores, I investigated a pooled Ridge accuracy of 3.29%. The Keras labels are unsigned bytes. In this environment scikit-learn 1.8.0's RidgeClassifier uses LabelBinarizer with a negative target of −1, which wrapped to 255. This reversed the intended target ordering. The [initial digit results](../external/invalid/) are invalid, including the apparently favorable reduction in mean RMSE from 12.597 to 0.242 points.

Before refitting, all three reviewers approved just one correction within the original budget. Convert the training labels for Ridge to signed int64, verify the binary targets are −1 and +1, then refit Ridge and recompute the affected digit analysis with the same seeds. Preserve the original neural network predictions and all XNLI outputs. No threshold, model selection or other protocol changes. The joint test remains failed.

## Results

**One external pass. The two-task replication failed.** Drawing new corruptions for each digit gave a much more precise measure of how far apart the models were. Every fixed panel already gave the right ranking on MNIST-C. On XNLI the largest practical risk was calling a close race a tie, and fresh draws did that more often.

Here is the decision under the [original protocol](https://github.com/mcrimi/doomed/blob/8cca281/docs/external.md), [alignment amendment](https://github.com/mcrimi/doomed/blob/180d381/docs/external.md) and [Ridge correction](https://github.com/mcrimi/doomed/blob/b449510/docs/external.md). The XNLI alignment failure on **4219 and 4220** stands independently of its numeric miss.

| Benchmark | Fixed → fresh mean RMSE (points) | Reduction (points) | Reduction (%) | Wrong verdicts, fixed → fresh | Upper bound on increase (points) | Decision |
|---|---:|---:|---:|---:|---:|---|
| MNIST-C | 8.347 → 0.253 | 8.093 | 96.96% | 0% → 0% | +1.293 | Pass |
| XNLI, exploratory | 0.346 → 0.267 | 0.079 | 22.76% | 0.586% → 1.125% | +1.832 | Ineligible, also below 25% |

Each system gets three evaluations per example, a fifth of the full grid. We measured the accuracy gaps on the full grid first, then used the archived predictions to measure how much a smaller evaluation would miss by. Both designs have the same number of predictions. Setup or switching costs can differ in practice, especially with language-specific classifiers.

The reported root mean square errors (RMSEs) are exact for the sampling designs. Fixed verdict risks enumerate all 455 triples. Fresh verdict risks use 20,000 panels. A zero observed risk in a simulation can still hide rare errors. The simultaneous 99% upper bounds address simulation uncertainty alone. No new tasks, seeds for training or model populations are covered.

### What the averages hide

| Benchmark | Comparison | Full gap (points) | Fixed RMSE | Fresh RMSE | Wrong verdicts, fixed → fresh |
|---|---|---:|---:|---:|---:|
| MNIST-C | MLP − Ridge | +14.776 | 5.527 | 0.243 | 0% → 0% |
| MNIST-C | CNN − Ridge | +38.210 | 8.322 | 0.271 | 0% → 0% |
| MNIST-C | CNN − MLP | +23.434 | 11.191 | 0.247 | 0% → 0% |
| XNLI | Logistic − NB | +2.434 | 0.394 | 0.277 | 0% → 0% |
| XNLI | SVM − NB | +1.520 | 0.404 | 0.299 | 0% → 0.050% |
| XNLI | SVM − logistic | −0.914 | 0.239 | 0.226 | 1.758% → 3.325% |

Logistic regression beat the SVM by 0.914 points. With the practical tie boundary at 0.50, a shift of about 0.414 points toward zero could erase the win. That happened in 8 of 455 fixed panels and 665 of 20,000 fresh panels. The fresh design reduced squared error even here, but more of its estimates crossed that particular boundary. Every observed error across the six primary comparisons was a missed winner. None chose the opposite winner. No full-grid comparison was a tie, so this test tells us little about false winners.

### Why the effect varies

A fixed panel repeats the same corruption or language across thousands of examples. If a particular corruption consistently favors one model, adding digits cannot average away the choice to include that corruption. A fresh triple per example breaks this dependence. The prespecified control randomly relabeled columns within each row, preserving all three models' outcomes together. Fixed RMSE fell from **8.347 to 0.357** on digits and **0.346 to 0.241** on language. Fresh RMSE stayed unchanged at 0.253 and 0.267. This single shuffle illustrates how much the result can depend on shared column identity.

The design comparison also follows directly from the variance formulas. For a single contrast, let each cell be the difference of two correctness indicators. Let V be the population variance across the 15 column means, and W the average of the within-row population variances. For n rows, the fixed and fresh variances of the estimated gap in proportion units are respectively **(2/7)V** and **(2/7)W/n**. The factor is (15 − 3)/(3 × 14) in both cases. Either design can have the smaller variance. This identity concerns the size of the gap. It gives no guarantee about crossing a decision threshold.

### Secondary designs

Positive reductions favor the first design. S fixes one variant per stratum, J redraws one per stratum per item, and R also balances counts across items. Differences use unrounded values.

| Task | Comparison | RMSE reduction (points) | Relative | Change in wrong verdicts (points) | 99% upper (points) |
|---|---|---:|---:|---:|---:|
| MNIST-C | J − S | 6.79305 | 96.52% | 0 | +1.293 |
| MNIST-C | R − S | 6.80426 | 96.68% | 0 | +1.293 |
| MNIST-C | R − J | 0.01122 | 4.58% | 0 | +1.828 |
| XNLI | J − S | 0.09455 | 26.13% | +0.620 | +1.913 |
| XNLI | R − S | 0.09458 | 26.13% | +0.613 | +1.906 |
| XNLI | R − J | 0.00002 | 0.009% | −0.007 | +1.822 |

**Decision.** Stop at the approved limit. The evidence supports varying corruptions to measure gap size for these digit models. It does not establish more reliable winner selection across benchmarks, or any advantage for a forecasting loss. A future proposal would have to specify which decision it improves and how it will test comparisons near the boundary.

## Reproduction

[Correctness for digits](../external/digits.npz) · [Correctness for language](../external/xnli.npz) · [All estimates](../external/risks.csv) · [Decision and controls](../external/summary.json) · [Tests](../test_external.py)

The archives contain Boolean correctness by example, variant and model, with variant and model names. No sentences or images are required for the analysis. On Python 3.12 with NumPy 2.3.5, run from the repo root.

```sh
python external_eval.py
python -m unittest -v test_external
```

[Scoring](../external_eval.py) uses [the Experiment 10 variance code](../sampling.py) with whole accuracy differences, converted to half units only for the verdict function. The tests enumerate small balanced designs and check that the correction preserved both neural predictions and every unaffected comparison. The Ridge regression test requires scikit-learn.

To also [refit the systems](../external_fit.py) in a fresh environment, run the commands below. These replace the working copies of the archives. Refit results may depend on numerical libraries and hardware. The committed scoring inputs are the reference.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r external/requirements.txt
python external_fit.py --download
python external_eval.py
python -m unittest -v test_external
```

The downloader requires curl and checks [SHA-256 hashes](../external/sources.sha256). The original Zenodo download returned HTTP 403, so the pinned mirror supplied the corruptions. Every label vector matched clean MNIST and the identity pixels matched by row. Both official XNLI release formats agreed on the two cross-language exceptions. All 75,150 test cells were retained. The cache held about 74 MiB of source data. Fitting, scoring and the correction took about 157 CPU-seconds combined, excluding setup and tests. No paid services were used.
