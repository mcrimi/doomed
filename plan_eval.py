"""Recompute the controlled plan comparisons from recorded scores, by seed."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
from collections import defaultdict

import numpy as np

from models import REPEATS
from motion import write
from plan_data import NFIT, NTEST, ROOT, TEST, TRAIN, read
from plan_train import KINDS

FAMILIES = {"known": ("H", "W"), "single": TEST[2:6], "double": TEST[6:], "all": TEST}


def average_precision(y, score):
    order = np.argsort(-score)
    hits = np.cumsum(y[order])
    ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    recalls = hits[ends] / hits[-1]
    return float(np.sum(np.diff(np.r_[0, recalls]) * hits[ends] / (1 + ends)))


def values(rows):
    return np.array([[int(r[k]) for k in ("L", "R")] for r in rows])


def matching(rows, valid):
    buckets = defaultdict(lambda: [[], []])
    for i in np.flatnonzero(valid):
        r = rows[i]
        buckets[r["v"], r["lead"], r["menu"]][int(r["L"])].append(i)
    weights = np.zeros(len(rows))
    pairs = []
    for sides in buckets.values():
        n = min(map(len, sides))
        if n:
            for side in sides:
                weights[side] = n / (2 * len(side))
            pairs.extend(zip(*sides, strict=False))
    return weights, np.array(pairs, dtype=int).reshape(-1, 2)


def coverage(domain):
    rows = read(domain)
    test = rows[NFIT * len(TRAIN) :]
    y = values(test).reshape(NTEST, len(TEST), 2)
    dec = y[:, :, 0] != y[:, :, 1]
    report = {
        "seeds": NTEST,
        "fit_matches": sum(int(r["fit_match"]) for r in test[:: len(TEST)]),
        "old_matches": sum(int(r["old_match"]) for r in test[:: len(TEST)]),
        "absent_images": sum(4 - int(r["L_frames"]) - int(r["R_frames"]) for r in rows),
    }
    for a, b in [("H", "W"), ("R2", "R8")]:
        i, j = TEST.index(a), TEST.index(b)
        changes = np.any(y[:, i] != y[:, j], axis=1)
        flips = changes & dec[:, i] & dec[:, j]
        v = np.array([int(r["v"]) for r in test[:: len(TEST)]])
        follows = (y[:, j, 0] - y[:, j, 1]) * v > 0
        report[a + "_" + b] = {
            "changes": int(changes.sum()),
            "flips": int(flips.sum()),
            "second_follows": int((flips & follows).sum()),
        }
    for name, menus in FAMILIES.items():
        member = np.isin(TEST, menus)
        use = dec & member
        _, pairs = matching(test, use.ravel())
        n = int(use.sum())
        report[name] = {
            "decisive": n,
            "seeds": int(use.any(1).sum()),
            "pairs": len(pairs),
            "table_ceiling": 1 - len(pairs) / n,
            "oracle": float(y[:, member].max(2).mean()),
            "coin": float(y[:, member].mean()),
        }
    report["usable"] = bool(
        report["single"]["pairs"] + report["double"]["pairs"] >= 80
        and report["double"]["decisive"] >= 200
        and report["double"]["seeds"] >= 100
    )
    return report


def rates(rows, output):
    y = values(rows)
    choice = np.sign(output[:, :, 0] - output[:, :, 1])
    credit = np.where(
        choice > 0,
        y[:, 0, None],
        np.where(choice < 0, y[:, 1, None], y.mean(1)[:, None]),
    )
    return credit


def paired(sample, credits, valid):
    den = valid.reshape(NTEST, -1).sum(1)
    num = (credits * valid[:, None]).reshape(NTEST, len(TEST), -1).sum(1)
    mass = sample @ den
    draws = (sample @ num)[mass > 0] / mass[mass > 0, None]
    return draws


def evaluate(domain):
    data = read(domain)
    rows = read(domain, "scores")
    if not all(
        all(a[k] == b[k] for k in a)
        for a, b in zip(data[NFIT * len(TRAIN) :], rows, strict=True)
    ):
        raise ValueError("Score / label drift")
    predictions = np.array(
        [
            [
                [
                    [float(r[f"{kind}_{seed}_{side}"]) for side in ("L", "R")]
                    for kind in KINDS
                ]
                for r in rows
            ]
            for seed in REPEATS
        ]
    )
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite logit")
    y = values(rows)
    dec = y[:, 0] != y[:, 1]
    clean = np.array([r["fit_match"] == r["old_match"] == "0" for r in rows])
    changes = np.any(y[:: len(TEST)] != y[1 :: len(TEST)], axis=1)
    base = values(data[: NFIT * len(TRAIN)]).reshape(NFIT, len(TRAIN), 2)
    prior = np.any(base[:, 0] != base[:, 1], axis=1)
    leads = np.array([int(r["lead"]) for r in data[: NFIT * len(TRAIN) : len(TRAIN)]])
    timing = np.array(
        [prior[leads == int(r["lead"])].mean() for r in rows[:: len(TEST)]]
    )
    draws = np.random.default_rng(2027).integers(NTEST, size=(4096, NTEST))
    counts = np.stack([np.bincount(d, minlength=NTEST) for d in draws]).astype(float)
    results = []
    ap = [
        {"init": "fit", "model": "timing", "ap": average_precision(changes, timing)},
        {"init": "none", "model": "constant", "ap": float(changes.mean())},
    ]
    intervals = []
    for init, out in [("ensemble", predictions.mean(0)), *zip(REPEATS, predictions)]:
        credit = rates(rows, out)
        prob = 1 / (1 + np.exp(-out))
        ranked = np.max(abs(prob[:: len(TEST)] - prob[1 :: len(TEST)]), axis=-1)
        for i, kind in enumerate(KINDS):
            ap.append(
                {
                    "init": init,
                    "model": kind,
                    "ap": average_precision(changes, ranked[:, i]),
                }
            )
        for group, menus in FAMILIES.items():
            for subset, include in (
                ("full", np.ones(len(rows), bool)),
                ("fresh", clean),
            ):
                mask = np.array([r["menu"] in menus for r in rows]) & include
                valid = mask & dec
                weights, pairs = matching(rows, valid)
                acc = credit[valid].mean(0)
                if group == "double" and init == "ensemble":
                    samples = paired(counts, credit, valid)
                    for i, k in enumerate(KINDS):
                        for j, ref in [(0, "direct"), (2, "shuffle")]:
                            if j == i:
                                continue
                            lo, hi = np.quantile(
                                samples[:, i] - samples[:, j], [0.025, 0.975]
                            )
                            intervals.append(
                                {
                                    "subset": subset,
                                    "model": k,
                                    "vs": ref,
                                    "delta": acc[i] - acc[j],
                                    "lo": lo,
                                    "hi": hi,
                                }
                            )
                for i, kind in enumerate(KINDS):
                    z = credit[:, i]
                    results.append(
                        {
                            "init": init,
                            "family": group,
                            "subset": subset,
                            "model": kind,
                            "n": int(mask.sum()),
                            "survival": z[mask].mean(),
                            "decisive": int(valid.sum()),
                            "correct": z[valid].sum(),
                            "accuracy": acc[i],
                            "balanced": np.average(z, weights=weights),
                            "pairs": len(pairs),
                            "both": (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(),
                        }
                    )
    write(ROOT / f"{domain}_metrics.csv", results)
    write(ROOT / f"{domain}_intervals.csv", intervals)
    write(ROOT / f"{domain}_timing.csv", ap)


if __name__ == "__main__":
    for name in ("doom", "catch"):
        evidence = coverage(name)
        (ROOT / f"{name}_support.json").write_text(
            json.dumps(evidence, indent=2) + "\n"
        )
        evaluate(name)
