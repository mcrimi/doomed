"""Optional provenance checks with the regenerated 01, 04 and 05 frames."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from decision import data, representations
from decision_data import OUT
from models import REPEATS, load_data
from motion import HISTORY
from score import retrieval


def key(frame):
    return hashlib.sha256(frame.tobytes()).digest()


def audit():
    rows, base, targets, _, _ = data()
    original = load_data()
    expected = json.loads(Path("results.json").read_text())["policies"]
    report = {}
    for seed in REPEATS:
        _, pred, real = representations(
            seed, base, targets, original["x"], original["future"]
        )
        for name, policy in expected.items():
            block = slice(1024, 1280) if name == "idle" else slice(1280, 1536)
            valid = original["valid"][block]
            observed = retrieval(pred[block][valid], real[block][valid])
            runs = policy["metrics"]["jepa"]["runs"]
            reported = next(r["retrieval"] for r in runs if r["seed"] == seed)
            if abs(observed - reported) > 1e-7:
                raise ValueError(f"Target mismatch for {name} {seed}")
            report[f"{name}_{seed}"] = observed

    with np.load(HISTORY) as f:
        previous = {key(x) for x in f["frames"]}
    with np.load(OUT / "views.npz") as f:
        keys = [key(x) for x in f["x"]]
    fit = {
        token for r, token in zip(rows, keys, strict=True) if r["condition"] == "fit"
    }
    training = set(Path("transfer/train_histories.txt").read_text().splitlines())
    paired = {}
    for r, token in zip(rows, keys, strict=True):
        if int(r["fit_match"]) != int(token in fit) or int(r["train_match"]) != int(
            token.hex() in training
        ):
            raise ValueError("Incorrect training overlap flags")
        if r["condition"] == "normal" and abs(int(r["v"])) == 4:
            paired.setdefault(r["seed"], []).append(
                (int(r["left"]) - int(r["right"]), token)
            )
    qualifying = [(a, b) for (l, a), (r, b) in paired.values() if l * r == -1]
    report["primary_pairs"] = len(qualifying)
    report["unique_pairs"] = len(set(qualifying))
    report["pairs_with_any_04_history"] = sum(
        a in previous or b in previous for a, b in qualifying
    )
    return report


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps(audit(), indent=2))
