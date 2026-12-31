"""Matched outcome-only and future-supervised policies. No test labels in fitting."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models import REPEATS
from motion import write
from plan_data import NFIT, NTEST, ROOT, TEST, TRAIN, codes, read

KINDS = ("direct", "jepa", "shuffle", "pixel", "last", "history", "plan")
EPOCHS = 20


def actions(menus):
    return torch.tensor(
        np.stack([[codes(k), -codes(k)] for k in menus]), dtype=torch.float32
    )


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(1200, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 32)
        )
        self.transition = nn.Sequential(
            nn.Linear(106, 128), nn.GELU(), nn.Linear(128, 64)
        )
        self.head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, history, commands, kind):
        if kind == "last":
            history = history[:, -1:].expand_as(history)
        elif kind == "plan":
            history = torch.zeros_like(history)
        if kind == "history":
            commands = torch.tensor([1.0, -1.0])[None, :, None].expand_as(commands)
        h = self.encoder(history).flatten(1)[:, None, None, :]
        h = h.expand(-1, commands.shape[-3], 2, -1)
        a = (
            commands[None].expand(len(history), -1, -1, -1)
            if commands.ndim == 3
            else commands
        )
        pred = self.transition(torch.cat((h, a), -1))
        return self.head(pred).squeeze(-1), pred.unflatten(-1, (2, 32))


def grayscale(a):
    return (
        torch.from_numpy(
            a.reshape(*a.shape[:-1], 3, 1200).mean(axis=-2, dtype=np.float32)
        )
        / 4080
    )


def load(domain):
    rows = read(domain)
    n = NFIT * len(TRAIN)
    with np.load(ROOT / f"{domain}_views.npz") as f:
        h = grayscale(f["history"])
        future = grayscale(f["future"][:n]).reshape(NFIT, len(TRAIN), 2, 2, 1200)
    center = h[:NFIT].mean((0, 1))
    rms = (h[:NFIT] - center).square().mean().sqrt()
    y = torch.tensor(
        [[int(r[k]) for k in ("L", "R")] for r in rows[:n]], dtype=torch.float32
    ).view(NFIT, len(TRAIN), 2)
    count = torch.tensor(
        [[int(r[k]) for k in ("L_frames", "R_frames")] for r in rows[:n]]
    ).view_as(y)
    mask = count[..., None] > torch.arange(2)
    return (h - center) / rms, (future - center) / rms, mask, y


def supervised(logits, y):
    gap = y[..., 0] - y[..., 1]
    margin = logits[..., 0] - logits[..., 1]
    return (
        F.binary_cross_entropy_with_logits(logits, y)
        + 0.5 * (F.softplus(-gap * margin) * gap.abs()).mean()
    )


def forecast_loss(kind, pred, target, frames, valid, offset):
    if kind == "pixel":
        error = (target(pred) - frames).square().mean(-1)
    else:
        with torch.no_grad():
            truth = F.layer_norm(target(frames), (32,))
            if kind == "shuffle":
                truth = truth.roll(offset, 0)
                valid = valid.roll(offset, 0)
        error = (pred - truth).square().mean(-1)
    return (error * valid).sum() / valid.sum().clamp_min(1)


def fit(data, kind, seed, *, train_commands=None, test_menus=TEST):
    h, images, mask, y = data
    torch.manual_seed(seed)
    net = Policy()
    extra = []
    latent = kind in ("jepa", "shuffle", "light", "projection")
    if kind == "projection":
        projection = nn.Linear(64, 64)
        nn.init.eye_(projection.weight)
        nn.init.zeros_(projection.bias)
        extra = list(projection.parameters())
    if kind == "pixel":
        target = nn.Linear(32, 1200)
        extra = list(target.parameters())
    elif latent:
        target = deepcopy(net.encoder).requires_grad_(False)
    opt = torch.optim.AdamW([*net.parameters(), *extra], lr=0.001, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    cmd = actions(TRAIN) if train_commands is None else train_commands
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(y), generator=gen).split(32):
            logits, pred = net(h[idx], cmd if cmd.ndim == 3 else cmd[idx], kind)
            loss = supervised(logits, y[idx])
            if kind == "norm":
                valid = mask[idx]
                loss = loss + 0.25 * (
                    pred.square().mean(-1) * valid
                ).sum() / valid.sum().clamp_min(1)
            if kind == "projection":
                pred = projection(pred.flatten(-2)).unflatten(-1, (2, 32))
            if latent or kind == "pixel":
                loss = loss + (0.025 if kind == "light" else 0.25) * forecast_loss(
                    kind,
                    pred,
                    target,
                    images[idx],
                    mask[idx],
                    int(rng.integers(1, len(idx))),
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if latent:
                with torch.no_grad():
                    for a, b in zip(
                        target.parameters(), net.encoder.parameters(), strict=True
                    ):
                        a.lerp_(b, 0.02)
    with torch.inference_mode():
        out = net.eval()(h[NFIT:], actions(test_menus), kind)[0].numpy()
        if out.shape != (NTEST, len(test_menus), 2) or not np.isfinite(out).all():
            raise ValueError("Bad prediction")
        return out.reshape(-1, 2)


def worker(job):
    domain, seed = job
    torch.set_num_threads(1)
    data = load(domain)
    result = {}
    for kind in KINDS:
        result[kind] = fit(data, kind, seed)
        print(domain, seed, kind, flush=True)
    return result


def run(domain):
    rows = read(domain)[NFIT * len(TRAIN) :]
    with ProcessPoolExecutor(3) as pool:
        for seed, run_preds in zip(
            REPEATS, pool.map(worker, [(domain, i) for i in REPEATS]), strict=True
        ):
            for k, preds in run_preds.items():
                for r, (l, rgt) in zip(rows, preds, strict=True):
                    r[f"{k}_{seed}_L"] = float(l)
                    r[f"{k}_{seed}_R"] = float(rgt)
    write(ROOT / f"{domain}_scores.csv", rows)


if __name__ == "__main__":
    for domain in sys.argv[1:] or ["doom", "catch"]:
        run(domain)
