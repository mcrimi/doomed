# Would one more tic have cost you the dodge?

Take one point in play. Imagine holding left. Now imagine waiting one tic and then holding left. Both predictions end at the same time. Can a model tell when those 29 milliseconds change whether you live?

## A shortcut worth beating

In the original [256 idle episodes](../branches.csv), count a rescue if the player lives through one second past the original death. Each possible start has a set of successful moves. Comparing adjacent starts gives 8,704 comparisons. **Only 511 change the set.** Always answering “nothing changes” gets 94.1% accuracy and misses every change. No consecutive starts switched directly between left alone and right alone.

Reproduce from the repository root with standard Python.

```python
from analyze import read

changes = []
for episode in read().values():
    wins = [(l > 35, r > 35) for l, r in zip(episode["L"], episode["R"])]
    changes.extend(a != b for a, b in zip(wins, wins[1:]))
print(sum(changes), len(changes))  # 511 8704
```

## What the training loss buys

[Do-JEPA](https://arxiv.org/abs/2609.37378) trains on differences between two latent futures from a common simulator state. [Delta-JEPA](https://arxiv.org/abs/2606.31232) instead decodes the action from a change over time. Here the distinction matters. A model can encode the direction of camera motion perfectly while missing every collision.

For squared error, let $e_L,e_R$ be the two latent prediction errors, $m=(e_L+e_R)/2$ and $d=(e_R-e_L)/2$. Then

$$
\tfrac12(\|e_L\|^2+\|e_R\|^2)+\lambda\|e_R-e_L\|^2
=\|m\|^2+(1+4\lambda)\|d\|^2.
$$

The added term puts more weight on errors in the effect of changing direction. It still admits constant embeddings if trained without safeguards. Compare against ordinary action-conditioned training on the **same branch pairs**, monitor latent variance and keep the target encoder fixed across comparisons when possible.

## Two tests

The [first comparison](experiment-01.md) now includes scene matching. The adjacent-tic test is still open.

1. **Match effects to scenes.** For two held-out seeds with the same prior policy, lead and prediction horizon, compute each predicted right-minus-left latent difference $p_i$ and its target $q_i$. Score one if $(p_i-p_j)^\top(q_i-q_j)>0$, zero for a negative result and half for ties. This asks whether matching effects to their own scenes gives lower total squared error than crossing them. Every constant predicted effect scores 50%. Use pre-impact targets to avoid trivially identifying a death screen. Scene-specific visual motion can still pass this test.
2. **Find the lost option.** From the same observed history, score four plans. Hold left or right now, or follow the original player for one tic before holding either direction. Rank scenes by the largest absolute change in predicted survival probability for either direction. Measure average precision against changes in the rescue set. Also measure realized survival from choosing an action. Compare with a direct predictor using the same history and with a timing-only control. Bootstrap entire seeds.

The pilot used hindsight to select moments. For a live test, sample ordinary play independently of future deaths, use a fixed horizon from each decision, and charge for false alarms. The result to look for is a gap between matching the right scene and recognizing that the last chance to act has arrived.
