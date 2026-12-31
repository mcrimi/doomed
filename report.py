"""Build the offline DOOMED article from the pilot and held-out results."""

import csv
import json
from pathlib import Path

from analyze import read

ROOT = Path(__file__).resolve().parent


def plan_data():
    def table(task, name):
        with (ROOT / "plans" / f"{task}_{name}.csv").open() as f:
            return list(csv.DictReader(f))

    result = {}
    for task in ("doom", "catch"):
        result[task] = {
            "first": {
                r["model"]: float(r["accuracy"])
                for r in table(task, "metrics")
                if r["family"] == "double"
                and r["init"] == "ensemble"
                and r["subset"] == "full"
            },
            "full": {
                r["model"]: {
                    "accuracy": float(r["accuracy"]),
                    "decisive": int(r["decisive"]),
                }
                for r in table(task, "grid_metrics")
                if r["init"] == "ensemble" and r["subset"] == "all"
            },
            "cells": {
                r["menu"]: {k: float(v) for k, v in r.items() if k != "menu"}
                for r in table(task, "grid_schedules")
            },
            "intervals": {
                r["model"]: {k: float(r[k]) for k in ("delta", "lo", "hi")}
                for r in table(task, "grid_intervals")
                if r["subset"] == "all"
                and r["vs"] == r["model"].split("_")[0] + "_direct"
            },
        }
    return result


def decision_data():
    counts = {}
    with (ROOT / "decision/responses.csv").open() as f:
        for r in csv.DictReader(f):
            values = counts.setdefault(r["condition"], {}).setdefault(
                r["rule"], [0, 0, 0]
            )
            if float(r["both"]) not in (0, 1):
                raise ValueError("Chart needs a separate category for ties")
            bucket = 0 if float(r["both"]) else 1 if float(r["response"]) > 0 else 2
            values[bucket] += 1
    return counts


def motion_data():
    def read_table(name):
        with (ROOT / "velocity" / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    cells = []
    for r in read_table("heatmap") + read_table("decoded_heatmap"):
        cells.append(
            {
                key: (v if key == "model" else float(v) if v else None)
                for key, v in r.items()
            }
        )
    probes = {}
    for r in read_table("probes"):
        if r["kind"] not in ("pixel", "blind", "jepa", "paired", "random"):
            continue
        layer = (
            probes.setdefault(r["test"], {})
            .setdefault(r["kind"], {})
            .setdefault(r["stage"], {})
        )
        layer[r["target"]] = layer.get(r["target"], 0) + float(r["r2"]) / 3
    return {
        "cells": cells,
        "probes": probes,
        "counts": json.loads((ROOT / "velocity/support.json").read_text()),
    }


def render(data, pilot):
    """Limit the embedded data to the fields displayed by the article."""
    with (ROOT / "override.csv").open() as handle:
        overrides = list(csv.DictReader(handle))
    rows = []
    for key, title in [
        ("base", "No intervention"),
        *data["models"].items(),
        ("best", "Best side at alarm"),
    ]:
        counts = []
        for moving in ["False", "True"]:
            group = [r for r in overrides if r["moving"] == moving]
            if len(group) != 256:
                raise ValueError("Missing prospective episodes")
            count = sum(
                max(int(r["left"]), int(r["right"])) if key == "best" else float(r[key])
                for r in group
            )
            counts.append(f"<td>{count:g}</td>")
        rows.append(f"<tr><th scope='row'>{title}</th>{''.join(counts)}</tr>")
    report = {"models": data["models"], "policies": {}, "pilot": pilot}
    report["motion"] = motion_data()
    report["decision"] = decision_data()
    report["plans"] = plan_data()
    report["shifts"] = json.loads((ROOT / "transfer/summary.json").read_text())
    for name in ("idle", "moving"):
        policy = data["policies"][name]
        cases = [
            {key: c[key] for key in ("seed", "death", "y", "scores")}
            for c in policy["cases"]
        ]
        if len({c["seed"] for c in cases}) != len(cases):
            raise ValueError(f"Repeated seed on the {name} test")
        for model in data["models"]:
            if len(cases) != policy["metrics"][model]["n"]:
                raise ValueError(f"Missing {model} cases on the {name} test")
        report["policies"][name] = {"metrics": policy["metrics"], "cases": cases}
    content = json.dumps(report, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    return (
        (ROOT / "report.html")
        .read_text()
        .replace("__DOOMED_RESULTS__", content)
        .replace("__TRIALS__", "".join(rows))
    )


if __name__ == "__main__":
    results = json.loads((ROOT / "results.json").read_text())
    pilot_case = read(ROOT / "branches.csv")[122]
    (ROOT / "doomed.html").write_text(render(results, pilot_case))
