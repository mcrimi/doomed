"""Intervene on either side of the transition / scorer boundary in Action JEPA."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
import json
from collections import defaultdict

import numpy as np
import torch

from decision_data import CHECKS, OUT, configurations
from frozen import fingerprint, load, scores
from models import REPEATS, Predictor
from motion import write
from motion_probes import decode, metric
from score import ridge


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def data():
    rows = read("forks")
    expected = [
        (s, k, p, v) for k, p, seeds, vs in configurations() for s in seeds for v in vs
    ]
    if [
        (int(r["seed"]), r["condition"], int(r["speed"]), int(r["v"])) for r in rows
    ] != expected:
        raise ValueError("Missing or misaligned fork")
    with np.load(OUT / "targets.npz", allow_pickle=False) as f:
        targets = dict(f)
    if fingerprint(targets) != json.loads((OUT / "targets.json").read_text()):
        raise ValueError("Wrong EMA target")
    base = load()
    with np.load(OUT / "views.npz") as f:
        x, future = [
            torch.tensor(f[name].astype("float32")) / 4080
            - torch.from_numpy(base["mean"])
            for name in ("x", "future")
        ]
    if x.shape != (len(rows), 3, 3600) or future.shape != (len(rows), 2, 3600):
        raise ValueError("Wrong image count")
    return rows, base, targets, x, future


@torch.inference_mode()
def representations(seed, base, targets, x, future):
    net = Predictor("jepa").eval()
    net.load_state_dict(
        {k: torch.from_numpy(base[f"jepa-{seed}/{k}"]) for k in net.state_dict()}
    )
    pred, hist = net(x)
    net.encoder.load_state_dict(
        {k: torch.from_numpy(targets[f"{seed}/{k}"]) for k in net.encoder.state_dict()}
    )
    real = net.encoder(future)
    return hist.flatten(1).numpy(), pred.numpy(), real.numpy()


def components(z):
    a, b = z.astype(float).transpose(1, 0, 2)
    return (a + b) / 2, a - b


def shared(z, y, fit):
    # Reproduce the original shared survival regression, on the new split.
    features = z[fit].reshape(-1, z.shape[-1])
    labels = y[fit].ravel()
    w = ridge(features - features.mean(0), labels - labels.mean())
    return components(z)[1] @ w


def contrast(d, label, fit, shuffle=False):
    # Scale only. A nonzero intercept would make this impossible to implement
    # with one linear scorer applied identically to both actions.
    a = d / np.maximum(np.sqrt(np.mean(d[fit] ** 2, axis=0)), 1e-8)
    y = label[fit]
    if shuffle:
        y = np.random.default_rng(2027).permutation(y)
    return a @ ridge(a[fit], y)


def cosine(a, b):
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(1), norm, out=np.full(len(a), np.nan), where=norm > 0)


def main():
    torch.set_num_threads(2)
    rows, base, targets, x, future = data()
    group = np.array([r["condition"] for r in rows])
    v = np.array([int(r["v"]) for r in rows])
    vy = np.array([float(r["vy"]) for r in rows])
    y = np.array([[int(r[k]) for k in ("left", "right")] for r in rows])
    gap = y[:, 0] - y[:, 1]
    complete = np.array([r["left_frame"] == r["right_frame"] == "1" for r in rows])
    fit = (group == "fit") & complete
    test = group != "fit"
    fresh = np.array([r["train_match"] == r["fit_match"] == "0" for r in rows])
    frozen = scores(base, x)["jepa"]
    original = frozen[:, 0] - frozen[:, 1]
    margins = defaultdict(list)
    velocity = []
    angles = []
    for seed in REPEATS:
        prefix = f"jepa-{seed}/"
        hist, pred, real = representations(seed, base, targets, x, future)
        margins["history"].append(decode(hist, gap, fit))
        features = {"history": hist}
        for source, z in [("pred", pred), ("real", real)]:
            m, d = components(z)
            w = base[prefix + "w"]
            old = (z - base[prefix + "mu"]) @ w + base[prefix + "bias"]
            np.testing.assert_allclose(
                old[:, 0] - old[:, 1], d @ w, atol=1e-5, rtol=1e-5
            )
            margins[source + "_frozen"].append(old[:, 0] - old[:, 1])
            margins[source + "_shared"].append(shared(z, y, fit))
            margins[source + "_diff"].append(contrast(d, gap, fit))
            margins[source + "_mean"].append(decode(m, gap, fit))
            margins[source + "_joint"].append(decode(np.column_stack((m, d)), gap, fit))
            if source == "pred":
                margins["shuffle"].append(contrast(d, gap, fit, True))
            features[source + "_mean"] = m
            features[source + "_diff"] = d
            features[source + "_pair"] = z.reshape(len(z), -1)
        for key, featureset in features.items():
            for shuffle in (False, True):
                z = decode(featureset, vy, fit, shuffle)
                for name in CHECKS:
                    mask = (group == name) & complete
                    use = mask & fresh
                    velocity.append(
                        dict(
                            init=seed,
                            condition=name,
                            features=key,
                            shuffle=int(shuffle),
                            n=int(mask.sum()),
                            **metric(vy[mask], z[mask]),
                            fresh_n=int(use.sum()),
                            fresh_r2=metric(vy[use], z[use])["r2"],
                        )
                    )
        for name in CHECKS:
            a, b = [np.flatnonzero((group == name) & (v == sign)) for sign in (-4, 4)]
            keep = complete[a] & complete[b] & (gap[a] * gap[b] == -1)
            a, b = a[keep], b[keep]
            for part in ("diff", "mean"):
                p, r = [features[k + "_" + part] for k in ("pred", "real")]
                dp, dr = p[b] - p[a], r[b] - r[a]
                for idx, c, pn, rn in zip(
                    a,
                    cosine(dp, dr),
                    np.linalg.norm(dp, axis=1),
                    np.linalg.norm(dr, axis=1),
                    strict=True,
                ):
                    angles.append(
                        {
                            "seed": rows[idx]["seed"],
                            "condition": name,
                            "init": seed,
                            "part": part,
                            "cosine": c,
                            "pred_norm": pn,
                            "real_norm": rn,
                        }
                    )
    ensemble = {k: np.mean(a, axis=0) for k, a in margins.items()}
    np.testing.assert_allclose(ensemble["pred_frozen"], original, atol=1e-10)
    np.testing.assert_array_equal(np.sign(ensemble["pred_frozen"]), np.sign(original))
    output = []
    for i in np.flatnonzero(test):
        r = dict(rows[i])
        for key, value in ensemble.items():
            if not np.isfinite(value[i]):
                raise ValueError(f"Nonfinite {key}")
            r[key] = value[i] if complete[i] or not key.startswith("real_") else None
        output.append(r)
    write(OUT / "margins.csv", output)
    write(OUT / "probes.csv", velocity)
    write(OUT / "alignment.csv", angles)


if __name__ == "__main__":
    main()
