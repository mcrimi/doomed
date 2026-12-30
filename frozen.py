"""Recover the unchanged linear rules and verify all policies before transfer."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models import KINDS, REPEATS, Predictor, load_data
from override import play, train_alarm
from rooms import arena
from score import ridge

SNAPSHOT = Path("transfer/frozen.npz")
MANIFEST = Path("transfer/parameters.json")


def features(x, key):
    frames = x if key == "direct" else x[:, -1:]
    folded = frames.reshape(len(frames), -1, 40)
    return (folded[:, :, :20] - folded[:, :, ::-1][:, :, :20]).reshape(len(frames), -1)


def fingerprint(values):
    return {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in values.items()}


def restore(data):
    n = data["n"]
    # Recover the exact deterministic coefficients used in the original runs.
    with arena("original") as game:
        center, alarm = train_alarm(game, data)
    values = {"center": center, "alarm": alarm, "mean": data["mean"].numpy()}
    for key in ["ridge", "direct"]:
        x = features((data["x"][:n] + data["mean"]).numpy(), key)
        values[key] = ridge(x, data["y"][:n, 1] - data["y"][:n, 0])
    for kind in KINDS:
        for seed in REPEATS:
            stem = f"{kind}-{seed}"
            run = torch.load(
                f"weights/{stem}.pt", map_location="cpu", weights_only=True
            )
            if not torch.equal(run["mean"], data["mean"]):
                raise ValueError("Mismatched training input mean")
            for name, value in run["model"].items():
                values[f"{stem}/{name}"] = value.numpy()
            with np.load(f"weights/{stem}-probe.npz") as probe:
                for name in probe:
                    values[f"{stem}/{name}"] = probe[name]
    return values


def load():
    with np.load(SNAPSHOT, allow_pickle=False) as f:
        values = dict(f)
    if fingerprint(values) != json.loads(MANIFEST.read_text()):
        raise ValueError("Parameter fingerprints differ from the frozen experiment")
    return values


@torch.inference_mode()
def scores(values, x):
    """x is a batch of centered inputs, three frames per decision."""
    choices = {}
    for key in ("ridge", "direct"):
        s = features(x.numpy() + values["mean"], key) @ values[key]
        choices[key] = np.stack([-s, s], axis=1)
    for kind in KINDS:
        runs = []
        for seed in REPEATS:
            prefix = f"{kind}-{seed}/"
            net = Predictor(kind).eval()
            net.load_state_dict(
                {
                    name: torch.from_numpy(values[prefix + name])
                    for name in net.state_dict()
                }
            )
            pred = net(x)[0].numpy()
            runs.append(
                (pred - values[prefix + "mu"]) @ values[prefix + "w"]
                + values[prefix + "bias"]
            )
        choices[kind] = np.mean(runs, axis=0)
    return choices


def verify(values, data):
    old = json.loads(Path("results.json").read_text())["policies"]
    cases = old["idle"]["cases"] + old["moving"]["cases"]
    for name, score in scores(values, data["x"]).items():
        np.testing.assert_allclose(
            score[data["n"] :], [r["scores"][name] for r in cases], rtol=1e-6, atol=1e-7
        )
    with Path("override.csv").open() as handle:
        records = list(csv.DictReader(handle))
    views = []
    with arena("original") as game:
        for r in records:
            base, tic, y, view = play(
                game,
                int(r["seed"]),
                r["moving"] == "True",
                (values["center"], values["alarm"]),
            )
            if (base, tic, *y) != (
                int(r["base"]),
                int(r["tic"]) if r["tic"] else None,
                int(r["left"]),
                int(r["right"]),
            ):
                raise ValueError(f"Old replay differs at {r['seed']}")
            views.append(view if view is not None else np.zeros((3, 3600)))
    x = torch.tensor(np.stack(views), dtype=torch.float32) - data["mean"]
    for key, pred in scores(values, x).items():
        for r, (left, right) in zip(records, pred):
            a, b = int(r["left"]), int(r["right"])
            if float(r[key]) != (
                a if left > right else b if left < right else (a + b) / 2
            ):
                raise ValueError(f"Old {key} decision differs at {r['seed']}")
    print("Verified 512 historical direction tests and 512 alarm episodes.")


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = load_data()
    values = restore(data)
    verify(values, data)
    MANIFEST.parent.mkdir(exist_ok=True)
    hashes = fingerprint(values)
    if MANIFEST.exists() and hashes != json.loads(MANIFEST.read_text()):
        raise ValueError("Original parameter fingerprints changed")
    MANIFEST.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    with np.load("forks.npz") as f:
        digests = [
            hashlib.sha256(x.tobytes()).hexdigest() for x in f["context"][: data["n"]]
        ]
    Path("transfer/train_histories.txt").write_text("\n".join(digests) + "\n")
    np.savez_compressed(SNAPSHOT, **values)
