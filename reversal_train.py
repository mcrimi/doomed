"""Exercise both command spans with 7 plans per scene, including the shared H, W."""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from models import REPEATS
from plan_data import NFIT, NTEST, ROOT, TRAIN
from plan_train import actions, fit, grayscale, load
from reversal_data import EXTRA, GRID, read_grid

SETTINGS = ("original", "expanded")
VARIANTS = ("direct", "jepa", "norm", "projection", "light", "shuffle")


def menus(index):
    return ("H", "W", *(f"R{1 + (index + j) % 9}" for j in range(5)))


def datasets(domain):
    h, images, mask, y = load(domain)
    rows = read_grid(domain)[: NFIT * len(EXTRA)]
    with np.load(ROOT / f"{domain}_grid_views.npz") as f:
        raw = grayscale(f["history"])
        future = grayscale(f["future"]).reshape(NFIT, len(EXTRA), 2, 2, 1200)
    center = raw[:NFIT].mean((0, 1))
    rms = (raw[:NFIT] - center).square().mean().sqrt()
    history = (raw - center) / rms
    torch.testing.assert_close(history[:NFIT], h[:NFIT], rtol=0, atol=0)
    del h
    new_y = torch.tensor(
        [[int(r[k]) for k in ("L", "R")] for r in rows], dtype=torch.float32
    ).view(NFIT, -1, 2)
    count = torch.tensor(
        [[int(r[k]) for k in ("L_frames", "R_frames")] for r in rows]
    ).view_as(new_y)
    new_mask = count[..., None] > torch.arange(2)
    keys = TRAIN + EXTRA
    ix = torch.tensor([[keys.index(k) for k in menus(i)] for i in range(NFIT)])

    def select(a, b):
        return torch.cat((a, b), 1)[torch.arange(NFIT)[:, None], ix]

    expanded = (
        history,
        select(images, (future - center) / rms),
        select(mask, new_mask),
        select(y, new_y),
    )
    return {
        "original": ((history, images, mask, y), None),
        "expanded": (expanded, actions(keys)[ix]),
    }


def worker(job):
    domain, seed = job
    torch.set_num_threads(1)
    result = {}
    for name, (data, cmd) in datasets(domain).items():
        for kind in VARIANTS:
            if name == "expanded" and kind == "shuffle":
                continue
            scores = fit(data, kind, seed, train_commands=cmd, test_menus=GRID)
            result[name + "_" + kind] = (
                scores[:, 0].astype(float) - scores[:, 1]
            ).reshape(NTEST, len(GRID))
        print(domain, name, seed, flush=True)
    return result


def run(domain):
    with ProcessPoolExecutor(3) as pool:
        outputs = list(pool.map(worker, [(domain, s) for s in REPEATS]))
    margins = {k: np.stack([a[k] for a in outputs]) for k in outputs[0]}
    np.savez_compressed(ROOT / f"{domain}_grid_margins.npz", **margins)


if __name__ == "__main__":
    for d in sys.argv[1:] or ["catch", "doom"]:
        run(d)
