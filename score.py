"""Fit readouts on train predictions, evaluate against fresh engine seeds."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from metrics import evaluate
from models import KINDS, REPEATS, Predictor, load_data

NAMES = {
    "ridge": "Single frame",
    "direct": "Direct history",
    "pixel": "Pixels",
    "blind": "Blind JEPA",
    "jepa": "Action JEPA",
    "paired": "Paired JEPA",
}


def retrieval(predicted, observed):
    """Compare every two scenes with swapping their observed R-L differences."""
    a, b = [
        x[:, 1].astype(float) - x[:, 0].astype(float) for x in (predicted, observed)
    ]
    if len(a) < 2:
        raise ValueError("Need at least two pairs")
    pair = a @ b.T
    own = pair.diagonal()
    margin = (own[:, None] + own[None, :]) - (pair + pair.T)
    wins = np.sign(margin[np.triu_indices(len(a), 1)])
    return float((wins.mean() + 1) / 2)


def ridge(features, labels):
    x = features.astype(float)
    if x.shape[1] > len(x):
        return x.T @ np.linalg.solve(x @ x.T + np.eye(len(x)), labels)
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ labels)


def baseline(data, history):
    frames = data["x"] + data["mean"]
    if not history:
        frames = frames[:, -1:]
    folded = frames.numpy().reshape(len(frames), -1, 40)
    x = (folded[:, :, :20] - folded[:, :, ::-1][:, :, :20]).reshape(len(frames), -1)
    n = data["n"]
    w = ridge(x[:n], data["y"][:n, 1] - data["y"][:n, 0])
    s = x @ w
    return np.stack([-s, s], axis=1)


@torch.no_grad()
def predict(data, kind, seed, directory=Path("weights")):
    run = torch.load(
        directory / f"{kind}-{seed}.pt", map_location="cpu", weights_only=True
    )
    if not torch.equal(run["mean"], data["mean"]):
        raise ValueError("checkpoint has different training normalization")
    model = Predictor(kind).eval()
    model.load_state_dict(run["model"])
    target = deepcopy(model.encoder)
    target.load_state_dict(run["target"])
    predicted, z = model(data["x"])
    truth = data["future"] if kind == "pixel" else target(data["future"])
    a, b = predicted.numpy(), truth.numpy()
    # The same readout is applied to either action, no branch ID or future fed to it.
    n = data["n"]
    features = a[:n].reshape(2 * n, -1)
    mu = features.mean(0)
    y = data["y"][:n].flatten()
    w = ridge(features - mu, y - y.mean())
    score = (a - mu) @ w + y.mean()
    np.savez(directory / f"{kind}-{seed}-probe.npz", w=w, mu=mu, bias=y.mean())
    diag = {
        "loss": run["losses"],
        "train_encoder_std": float(z[:n].flatten(0, 1).std(0).mean()),
        "train_prediction_std": float(predicted[:n].flatten(0, 1).std(0).mean()),
    }
    return score, a, b, diag


def run_experiment(data):
    n = data["n"]
    count = (len(data["seed"]) - n) // 2
    outcomes = {"models": NAMES, "policies": {}, "fits": {}}
    for k, policy in enumerate(["idle", "moving"]):
        sl = slice(n + k * count, n + (k + 1) * count)
        seeds, y = data["seed"][sl], data["y"][sl]
        mask = data["valid"][sl]
        preds = {
            key: baseline(data, key == "direct")[sl] for key in ["ridge", "direct"]
        }
        metrics = {}
        for kind in KINDS:
            scores, match, runs = [], [], []
            for seed in REPEATS:
                score, pred, truth, diag = predict(data, kind, seed)
                scores.append(score[sl])
                match.append(retrieval(pred[sl][mask], truth[sl][mask]))
                result = evaluate(seeds, y, score[sl])
                runs.append(
                    {
                        "seed": seed,
                        "retrieval": match[-1],
                        "decisive_accuracy": result["decisive_accuracy"],
                        "survival": result["survival"],
                    }
                )
                outcomes["fits"][f"{kind}-{seed}"] = diag
            preds[kind] = np.mean(scores, axis=0)
            metrics[kind] = {
                "retrieval": float(np.mean(match)),
                "n_complete": int(mask.sum()),
                "runs": runs,
            }
        for name, s in preds.items():
            info = metrics.setdefault(name, {})
            info.update(evaluate(seeds, y, s, preds["jepa"]))
            print(
                policy,
                name,
                info["n_decisive"],
                round(info["decisive_accuracy"], 3),
                round(info["survival"], 3),
                round(info.get("retrieval", -1), 3),
                flush=True,
            )
        cases = [
            {
                "seed": int(seeds[i]),
                "death": int(data["death"][sl][i]),
                "y": y[i].tolist(),
                "complete": bool(mask[i]),
                "scores": {name: s[i].tolist() for name, s in preds.items()},
            }
            for i in range(count)
        ]
        outcomes["policies"][policy] = {"cases": cases, "metrics": metrics}
    return outcomes


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = run_experiment(load_data())
    Path("results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
