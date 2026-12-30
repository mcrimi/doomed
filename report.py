"""Build the offline DOOMED article from the pilot and held-out results."""

import csv
import json
from pathlib import Path

from analyze import read

ROOT = Path(__file__).resolve().parent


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
