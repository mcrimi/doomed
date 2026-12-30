"""Paired evaluation from the published 05 margins, without game frames."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json

import numpy as np

from decision import read
from decision_data import CHECKS, OUT, TEST
from motion import VELOCITIES, write

RULES = (
    "pred_frozen",
    "pred_shared",
    "pred_diff",
    "pred_mean",
    "pred_joint",
    "history",
    "shuffle",
    "real_frozen",
    "real_shared",
    "real_diff",
    "real_mean",
    "real_joint",
)
N = len(TEST)
DRAWS = 4096


def resamples():
    order = np.random.default_rng(2027).integers(N, size=(DRAWS, N))
    return np.stack([np.bincount(b, minlength=N) for b in order]).astype(float)


def intervals(counts, values, mass):
    # values: seed × method. The same draws and denominators apply to every method.
    den = counts @ mass
    keep = den > 0
    rates = (counts[keep] @ values) / den[keep, None]
    gaps = rates - rates[:, :1]
    return np.quantile(gaps, [0.025, 0.975], axis=0), rates


def summarize(rows):
    counts = resamples()
    results = []
    diagnostic = {}
    responses = []
    for condition in CHECKS:
        group = [r for r in rows if r["condition"] == condition]
        if [(int(r["seed"]), int(r["v"])) for r in group] != [
            (s, v) for s in TEST for v in VELOCITIES
        ]:
            raise ValueError("Unpaired velocity grid")

        def field(key, group=group):
            return np.array(
                [float(r[key]) if r[key] else np.nan for r in group]
            ).reshape(N, -1)

        left, right = field("left"), field("right")
        dec = left != right
        complete = (field("left_frame") * field("right_frame")) == 1
        fresh = field("train_match") + field("fit_match") == 0
        out = np.stack([field(key) for key in RULES], axis=2)
        if not (
            np.isfinite(out[:, :, :7]).all()
            and np.array_equal(np.isfinite(out[:, :, 7:]).all(2), complete)
        ):
            raise ValueError("Missing score or incorrect mask")
        survival = np.where(
            out > 0,
            left[:, :, None],
            np.where(out < 0, right[:, :, None], (left + right)[:, :, None] / 2),
        )
        pairs = (left[:, 0] - right[:, 0]) * (left[:, -1] - right[:, -1]) == -1
        both = survival[:, 0] * survival[:, -1]

        # Exploratory decomposition. Orient the second margin toward its
        # correct move, then compare the half-shift to the persistent bias.
        for i in np.flatnonzero(pairs & complete[:, 0] & complete[:, -1]):
            for k, rule in enumerate(RULES):
                minus, plus = out[i, 0, k], out[i, -1, k]
                bias = (plus + minus) / 2
                response = (plus - minus) / 2 * (left[i, -1] - right[i, -1])
                responses.append(
                    {
                        "condition": condition,
                        "seed": TEST[i],
                        "rule": rule,
                        "offset": bias,
                        "response": response,
                        "both": both[i, k],
                    }
                )

        def measure(
            metric, mag, valid, credits, subset, methods, condition=condition, both=both
        ):
            if not valid.any():
                return
            mass = valid.sum(1)
            wins = (credits[:, :, : len(methods)] * valid[:, :, None]).sum(1)
            total = mass.sum()
            (lo, hi), rates = intervals(counts, wins, mass)
            point = wins.sum(0) / total
            for i, rule in enumerate(methods):
                results.append(
                    {
                        "condition": condition,
                        "subset": subset,
                        "metric": metric,
                        "magnitude": mag,
                        "rule": rule,
                        "n": int(total),
                        "wins": wins[:, i].sum(),
                        "rate": point[i],
                        "delta": point[i] - point[0],
                        "lo": lo[i],
                        "hi": hi[i],
                    }
                )
            if metric == "pairs" and subset == "complete":
                details = {}
                for i in range(7, 12):
                    j = i - 7
                    bounds = np.quantile(rates[:, i] - rates[:, j], [0.025, 0.975])
                    details[RULES[j].split("_", 1)[1]] = {
                        "real_minus_pred": point[i] - point[j],
                        "lo": bounds[0],
                        "hi": bounds[1],
                    }
                mask = valid[:, 0]

                # Cross-tabulate pair success for the two single-component interventions.
                def cross(sample):
                    if not np.isin(sample, [0, 1]).all():
                        raise ValueError("Ties require separate cross-tabulation")
                    return np.bincount(
                        (2 * sample[:, 1] + sample[:, 7]).astype(int), minlength=4
                    ).tolist()

                diagnostic[condition] = {
                    "matched": details,
                    "all": cross(both[mask]),
                    "frozen_misses": cross(both[mask & (both[:, 0] == 0)]),
                }

        subsets = [("complete", complete, RULES), ("fresh", complete & fresh, RULES)]
        if not complete.all():
            subsets.append(("all_predictions", np.ones_like(complete), RULES[:7]))
        for name, mask, methods in subsets:
            measure(
                "pairs",
                4,
                (pairs & mask[:, 0] & mask[:, -1])[:, None],
                both[:, None],
                name,
                methods,
            )
            for mag in ["all", 0, 1, 2, 3, 4]:
                valid = mask if mag == "all" else mask & (abs(field("v")) == mag)
                measure("accuracy", mag, valid & dec, survival, name, methods)
                measure("survival", mag, valid, survival, name, methods)
    return results, diagnostic, responses


if __name__ == "__main__":
    results, diagnostic, responses = summarize(read("margins"))
    write(OUT / "results.csv", results)
    write(OUT / "responses.csv", responses)
    (OUT / "swaps.json").write_text(
        json.dumps(diagnostic, indent=2, allow_nan=False) + "\n"
    )
