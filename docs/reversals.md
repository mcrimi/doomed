# 09 · Is the forecasting penalty real?

## Follow-up plan before held-out collection

The primary gain predicted in [06–08](plans.md) failed. On four unseen double reversals the JEPA-style auxiliary loss trailed direct by 3.7 points in Doom and 19.6 points in Catch. In Catch all three fits lost. Shuffled futures performed similarly. The Catch difference was especially large on B25. This justifies the prespecified failure investigation. There are two reasons to hesitate.

1. The seven training commands span only six dimensions. After training exclusively on odd reversal times, the actions at tics 2 and 3 are identical in every training plan. So are 4 and 5, 6 and 7, 8 and 9. The first plan projection can assign different weights within those pairs without changing any training prediction. Testing on four schedules may magnify this problem.
2. A squared error on the policy bottleneck can alter optimization even with no information about the real future. It includes a penalty on the squared length of the predicted vector.

### Design

Freeze the earlier objectives, architecture, initializations, minibatches and unselected final epoch. Reuse the training scenes. In each environment test on 800 fresh seeds (7860–8659 Doom, 8660–9459 Catch) at the same velocity and lead distribution. Enumerate **all 36** pairs of distinct reversal times drawn from 1–9 tics. Always execute both mirror directions. Disclose missing images and input matches. Test never trains any readout. No further tuning.

- **Original coverage.** Reuse H, W and five odd reversals per scene.
- **Expanded coverage.** Keep H and W. For training scene index i starting at zero, take five cyclically consecutive reversals starting at 1 + (i mod 9) and wrapping around after 9. This covers all ten command dimensions at the same number of labels, training scenes and optimizer steps. Each schedule column varies by scene, so shuffle targets across scenes with the same schedule only on original coverage. Omit shuffled on expanded coverage.
- **Interventions.** Compare direct, JEPA, the original shuffled control, a zero-target control (same coefficient and mask, penalize the bottleneck's mean squared length alone), and JEPA with a separate trainable linear projection from 64 to 64 initialized to identity plus zero bias before the forecasting loss. The policy head still sees the original features. Report JEPA at one tenth of the loss weight as a sensitivity check. Keep the decoder out of scoring. The projection adds 4,160 training parameters.
- **Primary follow-up.** On Catch with expanded coverage, does the original auxiliary objective still hurt decisive accuracy by at least five points with a paired 95% interval below zero? Compare the projection and zero-target control with the original objective to distinguish useful supervision from a penalty on the shared features. Evaluate the same contrasts in Doom. Use ensembles, individual fits, 4,096 whole-seed resamples and the same balanced strata as before. Report full grid, the original four schedules and the other 32 separately. The full grid includes easier and harder cases. Changes on the original four use new test seeds.
- Treat other contrasts as exploratory. If a penalty survives, report how specific it is. Do not infer a general failure of JEPA from this joint training objective. Close this round after the follow-up regardless of sign.
