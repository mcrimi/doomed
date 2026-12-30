"""Tiny action-conditioned predictors. Dynamics fitting never receives survival labels."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DIM = 32
INPUT = 3 * 30 * 40
EPOCHS = 24
REPEATS = (17, 29, 43)
KINDS = ("pixel", "blind", "jepa", "paired")


class Predictor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(
            nn.Linear(INPUT, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, DIM)
        )
        self.transition = nn.Sequential(
            nn.Linear(3 * DIM + 2, 128), nn.GELU(), nn.Linear(128, DIM)
        )
        self.decoder = nn.Linear(DIM, INPUT) if kind == "pixel" else nn.Identity()
        self.register_buffer(
            "actions", torch.zeros(2, 2) if kind == "blind" else torch.eye(2)
        )

    def forward(self, context):
        z = self.encoder(context)
        history = z.flatten(1)[:, None, :].expand(-1, 2, -1)
        actions = self.actions.expand(len(z), -1, -1)
        pred = self.transition(torch.cat((history, actions), dim=2))
        return self.decoder(pred), z


def regularizer(x):
    # Variance floor and off-diagonal covariance penalty across observations.
    z = x.flatten(0, 1)
    z = z - z.mean(0)
    cov = z.T @ z / (len(z) - 1)
    diag = cov.diagonal()
    variance = F.relu(0.5 - torch.sqrt(diag + 1e-4)).mean()
    off = (cov - torch.diag(diag)).square().sum() / DIM
    return variance + 0.05 * off


def fit(context, future, kind, seed):
    torch.manual_seed(seed)
    model = Predictor(kind)
    target = deepcopy(model.encoder).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    shuffle = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(EPOCHS):
        epoch = []
        for indices in torch.randperm(len(context), generator=shuffle).split(64):
            x, y = context[indices], future[indices]
            prediction, encoded = model(x)
            truth = y if kind == "pixel" else target(y)
            error = prediction - truth
            loss = error.square().mean()
            if kind == "paired":
                loss = loss + (error[:, 1] - error[:, 0]).square().mean()
            if kind != "pixel":
                loss = loss + regularizer(encoded)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for t, p in zip(target.parameters(), model.encoder.parameters()):
                    t.lerp_(p, 0.02)
            epoch.append(loss.detach().item())
        losses.append(sum(epoch) / len(epoch))
    return model.eval(), target, losses


def fit_all(data, out=Path("weights")):
    n = data["n"]
    mask = data["valid"][:n]
    out.mkdir(exist_ok=True, parents=True)
    for kind in KINDS:
        for seed in REPEATS:
            model, target, losses = fit(
                data["x"][:n][mask], data["future"][:n][mask], kind, seed
            )
            torch.save(
                {
                    "model": model.state_dict(),
                    "target": target.state_dict(),
                    "losses": losses,
                    "mean": data["mean"],
                },
                out / f"{kind}-{seed}.pt",
            )
            print(kind, seed, round(losses[0], 5), round(losses[-1], 5), flush=True)


def load_data(path="forks.npz"):
    import numpy as np

    from dataset import TEST, TRAIN

    with np.load(path) as f:
        n = len(TRAIN)
        if f["seed"].tolist() != list(TRAIN) + list(TEST) * 2 or f[
            "moving"
        ].tolist() != [False] * (n + len(TEST)) + [True] * len(TEST):
            raise ValueError("unexpected split")
        x = torch.tensor(f["context"].astype("float32")).flatten(2) / 4080
        future = torch.tensor(f["future"].astype("float32")).flatten(2) / 4080
        mean = x[:n].mean((0, 1))
        return {
            "n": n,
            "seed": f["seed"],
            "death": f["death"],
            "y": f["y"],
            "valid": f["valid"],
            "mean": mean,
            "x": x - mean,
            "future": future - mean,
        }


if __name__ == "__main__":
    torch.set_num_threads(2)
    fit_all(load_data())
