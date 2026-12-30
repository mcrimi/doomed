# 05 · Where does the dodge break?

## Plan before scoring

[Experiment 04](velocity.md) found one correct pair in 426 cases where reversing fast lateral motion reversed the only escape. A probe could read velocity from the input history. This experiment tests which parts of the frozen Action JEPA pipeline still contain useful information.

Write L and R for the two predicted 32-dimensional embeddings four tics ahead. Each fit scores an action with the same affine function. The left advantage is therefore

    score(L) − score(R) = w · (L − R)

The common part M = (L + R)/2 cancels exactly. A successful probe on both futures together could read M while the deployed rule can only read D = L − R. Test the information available at both stages, then actually change one component at a time.

### Fixed sample

Use the same room, engine checks, positive-left convention and first-damage clock as 04. Hold either direction for 42 tics starting seven tics early. Record both real frames at +4. Never give these frames to a deployable model. If either is unavailable, retain the predicted decision and omit that fork from all comparisons involving the observed pair. Record exact pooled input matches with original training and the new fit split. Keep all seeds and report sensitivity after removing matches. Stop on replay drift, failed kinematics or mismatched weights, preserving seeds through technical fixes.

- Fit diagnostic regressions only on seeds 2644–2803 at projectile speeds 7, 10, 16 and player velocities −3, −1, 0, +1, +3. These are new outcome labels. No encoder, transition, original score or ensemble weight changes.
- Test seeds 2804–3059 at shot speed 10 using the original pulse, shot speed 13 using the original pulse and shot speed 10 using a different approach to the same position and velocity. Cross all three conditions with velocities −4 through +4. No ±4 or ±2 cases in fitting. The alternate pulse uses analog inputs (7, −6, −6, −3, −11) times requested velocity for (5, 3, 3, 3, 2) tics. Calibrate on old seed 1 only.
- Primary endpoint is the fraction correct on **both** members of matched ±4 pairs with opposite unique escapes at speed 10, original pulse. Secondary endpoints are accuracy on decisive forks and survival including ties between actions, stratified by magnitude and condition. A tied score earns half a correct decision. Multiply credits for paired success. Use 4,096 paired bootstrap draws of entire test seeds for 95% intervals on changes vs frozen, conditional on fits. Report denominators. The alternate pulse and speed 13 are transfer checks on the same seeds.

### Interventions and controls

1. Reproduce the deployed ensemble using the verified Experiment 03 snapshot. Average margins over fits 17, 29 and 43. Confirm that D alone reproduces the score gap. For each fit, predict signed starting velocity with standardized ridge probes on input history, predicted M, D and the ordered pair, plus the same summaries of real +4 frames encoded by the original moving-average target. Report held-out R² and absolute error, with shuffled velocity as a control.
2. **Replace only the scorer.** Fit the original shared survival ridge on the fresh calibration sample with the original penalty and centering. Also fit a linear rule on D alone to predict left minus right survival. Use no intercept or centering for D so this rule is exactly realizable by a shared linear scorer. Fit the same target on M alone, ordered (M,D) and input history with intercepts. These allow different roles for the branches. Standardize these diagnostic features on fit only (root mean square for D), ridge penalty 1 throughout. Include shuffled outcomes for the D rule. No hyperparameter search.
3. **Replace only the transition output.** Feed the actual encoded +4 frames into the original frozen scorer. Its training distribution was predictions, so this swap alone can mislead. Also compare predicted and real features with separate, matched shared, D, M and joint readouts trained on the same complete fit cases. Check whether the predicted change in D under momentum reversal points in the same direction as the observed change via cosine similarity on the primary pairs. Actual futures are a privileged diagnostic.
4. If rescoring predicted D repairs decisions, the frozen transition retains decision-relevant information even within the original scoring architecture. If M or joint helps much more, test for information canceled by shared scoring. If predicted features consistently trail real features under matched readouts, that supports a transition limitation. Both effects can coexist. Weak linear decoding cannot prove information is absent. A successful outcome probe may exploit motion shortcuts and does not establish faithful dynamics.
