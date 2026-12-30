"""Check exact input overlap, and recompute direction accuracy on novel contexts."""

import json
from pathlib import Path

import numpy as np

from metrics import evaluate


def audit():
    scores = json.loads(Path("results.json").read_text())
    with np.load("forks.npz") as data:
        views = data["context"]
        ids = data["seed"]
        moves = data["moving"]
    train = {x.tobytes() for x in views[ids < 1536]}
    print(len(train), "unique training histories")
    for policy in ["idle", "moving"]:
        cases = scores["policies"][policy]["cases"]
        idx = (ids >= 1536) & (moves == (policy == "moving"))
        assert ids[idx].tolist() == [r["seed"] for r in cases]
        keep = [x.tobytes() not in train for x in views[idx]]
        print(policy, "shared with train", ids[idx][np.logical_not(keep)])
        rows = [c for c, valid in zip(cases, keep) if valid]
        for name in scores["models"]:
            r = evaluate(
                [x["seed"] for x in rows],
                [x["y"] for x in rows],
                [x["scores"][name] for x in rows],
            )
            print(name, r["n_decisive"], round(r["decisive_accuracy"], 4))


if __name__ == "__main__":
    audit()
