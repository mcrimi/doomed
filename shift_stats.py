"""Summarize the transfer experiment. Only the recorded CSV and NumPy are required."""

import csv
import json
from pathlib import Path

import numpy as np

from metrics import paired_mean

MODELS = ("ridge", "direct", "pixel", "blind", "jepa", "paired")
CELLS = ("original", "taper", "fast", "both")
SEEDS = np.arange(2048, 2304)


def read_group(rows):
    rows = sorted(rows, key=lambda r: int(r["seed"]))
    if [int(r["seed"]) for r in rows] != SEEDS.tolist():
        raise ValueError("Missing, duplicate or misaligned seeds")

    def col(k):
        return np.array([int(r[k]) if r[k] else -1 for r in rows])

    l, r = col("left"), col("right")
    choices = {"base": col("base"), "best": np.maximum(l, r)}
    for model in MODELS:
        values = []
        for record, left, right in zip(rows, l, r):
            choice = record[model]
            if (choice == "") != (record["tic"] == "") or (
                choice == "" and left != right
            ):
                raise ValueError("Missing decision or invalid no-alarm record")
            values.append(
                {"L": left, "R": right, "=": (left + right) / 2, "": left}[choice]
            )
        choices[model] = np.array(values)
    return {
        "side": r - l,
        "trigger": col("tic"),
        "death": col("death"),
        "overlap": col("overlap") == 1,
        "choices": choices,
    }


def contrast(diff):
    point, ci = paired_mean(SEEDS, diff)
    return {"delta": point, "ci95": ci}


def summarize(cells):
    out = {}
    control = cells["original"]
    for cell, group in cells.items():
        side = group["side"]
        dec = side != 0
        matched = dec & (side == control["side"])
        alerts = group["trigger"] >= 0
        novel = dec & ~group["overlap"]
        result = {
            "n": len(side),
            "decisive": int(dec.sum()),
            "matched": int(matched.sum()),
            "overlap": int(group["overlap"].sum()),
            "novel_decisive": int(novel.sum()),
            "triggers": int(alerts.sum()),
            "median_death": float(np.median(group["death"])),
            "median_lead": float(np.median((group["death"] - group["trigger"])[alerts]))
            if alerts.any()
            else None,
            "same_death": int((group["death"] == control["death"]).sum()),
            "same_action_outcomes": int(
                (
                    (side == control["side"])
                    & (group["choices"]["best"] == control["choices"]["best"])
                ).sum()
            ),
            "models": {},
        }
        for key, v in group["choices"].items():
            ref = control["choices"][key]
            net = v - group["choices"]["base"]
            stats = {
                "survivors": float(v.sum()),
                "rescues": float(net.clip(min=0).sum()),
                "harms": float((-net).clip(min=0).sum()),
            }
            if cell != "original":
                stats["vs_original"] = contrast(v - ref)
                stats["change_in_gain"] = contrast(
                    net - (ref - control["choices"]["base"])
                )
            if cell == "both":
                stats["interaction"] = contrast(
                    v
                    - cells["taper"]["choices"][key]
                    - cells["fast"]["choices"][key]
                    + ref
                )
            if key in MODELS:
                for metric, slice_, data in [
                    ("accuracy", dec, v),
                    ("matched_accuracy", matched, v),
                    ("matched_original", matched, ref),
                    ("novel_accuracy", novel, v),
                ]:
                    stats[metric] = float(data[slice_].mean()) if slice_.any() else None
            result["models"][key] = stats
        out[cell] = result
    return out


def analyze(path=Path("transfer/trials.csv")):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 4 * len(CELLS) * len(SEEDS):
        raise ValueError("Unexpected record count")
    report = {}
    for task in ("alarm", "warning"):
        report[task] = {}
        for policy in ("idle", "moving"):
            raw = {
                k: read_group(
                    [
                        r
                        for r in rows
                        if (r["condition"], r["task"], r["policy"]) == (k, task, policy)
                    ]
                )
                for k in CELLS
            }
            report[task][policy] = summarize(raw)
    return report


if __name__ == "__main__":
    report = analyze()
    Path("transfer/summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for task, policies in report.items():
        for policy, cells in policies.items():
            print(
                task,
                policy,
                "alerts / lead / decisive / overlap / matched | base best",
                *MODELS,
            )
            for cell, r in cells.items():
                print(
                    cell,
                    *(
                        r[k]
                        for k in [
                            "triggers",
                            "median_lead",
                            "decisive",
                            "overlap",
                            "matched",
                        ]
                    ),
                    "|",
                    *[a["survivors"] for a in r["models"].values()],
                )
