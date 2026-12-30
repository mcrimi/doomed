"""Evaluate left/right survival decisions and paired differences on held-out seeds."""

import numpy as np

DRAWS = 4096


def _choices(scores, outcomes):
    scores = np.asarray(scores)
    if (
        scores.shape != outcomes.shape
        or scores.dtype.kind not in "biuf"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("scores must contain two finite real values per fork")
    left, right = scores.T
    ties = left == right
    survival = np.where(right > left, outcomes[:, 1], outcomes[:, 0])
    return np.where(ties, outcomes.mean(axis=1), survival), ties


def _ratios(seed_index, values, eligible):
    """Count each eligible row once. Resample whole engine seeds together."""
    denom = np.bincount(seed_index, weights=eligible)
    numer = np.bincount(seed_index, weights=values * eligible)
    n_eligible = np.count_nonzero(denom)
    if not n_eligible:
        return None, None
    point = float(numer.sum() / denom.sum())
    if n_eligible == 1:
        return point, None

    rng = np.random.default_rng(2027)
    draws = []
    n = len(denom)
    # Bound memory when evaluating many seeds. Within a draw, the model
    # and its comparator always see identical seeds with identical counts.
    batch = max(1, 500_000 // n)
    for start in range(0, DRAWS, batch):
        sample = rng.integers(n, size=(min(batch, DRAWS - start), n))
        count = denom[sample].sum(axis=1)
        total = numer[sample].sum(axis=1)
        # A sparse decisive slice may be empty in a particular draw.
        keep = count > 0
        draws.append(total[keep] / count[keep])
    ci = np.quantile(np.concatenate(draws), [0.025, 0.975])
    return point, ci.tolist()


def evaluate(seed, y, scores, reference=None):
    """Score N forks with observed (left, right) outcomes and action scores.

    Higher scores win. An exact tie uses the expected result of a fair coin.
    Decisive accuracy conditions on exactly one action surviving. Survival
    includes every fork, even those where neither or both actions survive.
    The ceiling is the survival of an oracle choosing between these two actions.

    Optional reference scores must follow the same row and column ordering.
    Deltas are candidate minus reference, computed per fork before aggregation.
    Each fork has equal weight. The 95% percentile intervals resample engine
    seeds with replacement, preserving repeated observations within a seed.
    They describe test-seed variation conditional on the trained models.
    Undefined points and intervals based on <2 eligible seeds are None.
    """
    seed, y = np.asarray(seed), np.asarray(y)
    if seed.ndim != 1 or seed.size == 0:
        raise ValueError("seed must be a nonempty vector")
    if seed.dtype.kind not in "iuUS" and (
        seed.dtype.kind != "f" or not np.isfinite(seed).all()
    ):
        raise ValueError("seeds must be finite numbers or strings")
    if y.shape != (seed.size, 2) or not np.isin(y, [0, 1]).all():
        raise ValueError("y must contain two binary outcomes per fork")
    y = y.astype(float)
    ids, index = np.unique(seed, return_inverse=True)
    decisive = y[:, 0] != y[:, 1]
    survival, ties = _choices(scores, y)
    result = {
        "n": len(y),
        "n_seeds": len(ids),
        "n_decisive": int(decisive.sum()),
        "n_decisive_seeds": len(np.unique(index[decisive])),
        "n_decisive_ties": int((ties & decisive).sum()),
        "ceiling": float(y.max(axis=1).mean()),
        "random_survival": float(y.mean()),
    }
    comparisons = {"": survival}
    if reference is not None:
        baseline, _ = _choices(reference, y)
        comparisons["delta_"] = survival - baseline
    for prefix, values in comparisons.items():
        for key, eligible in (
            ("survival", np.ones(len(y), dtype=bool)),
            ("decisive_accuracy", decisive),
        ):
            name = prefix + key
            result[name], result[name + "_ci95"] = _ratios(index, values, eligible)
    return result


def paired_mean(seed, values):
    """Mean per observation and 95% percentile interval resampling whole seeds."""
    values = np.asarray(values, dtype=float)
    if (
        values.ndim != 1
        or len(values) == 0
        or values.shape != np.shape(seed)
        or not np.isfinite(values).all()
    ):
        raise ValueError("expected one finite value per observation")
    return _ratios(
        np.unique(seed, return_inverse=True)[1],
        values,
        np.ones(len(values), dtype=bool),
    )
