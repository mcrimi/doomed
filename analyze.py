"""Read raw ViZDoom outcomes and score both survival horizons."""

import csv
import statistics
from pathlib import Path


def read(path="branches.csv"):
    data = {}
    with Path(path).open() as handle:
        for row in csv.DictReader(handle):
            seed, death, lead = (int(row[k]) for k in ("seed", "death", "lead"))
            case = data.setdefault(
                seed, {"death": death, "L": [None] * 35, "R": [None] * 35}
            )
            branch = case[row["direction"]]
            assert (
                case["death"] == death and 1 <= lead <= 35 and branch[lead - 1] is None
            )
            # Offset of fatal tic from original death. 36 indicates right censoring.
            delta = int(row["branch_death"]) - death if row["branch_death"] else 36
            assert -lead < delta <= 36
            branch[lead - 1] = delta
    assert all(None not in case[d] for case in data.values() for d in "LR")
    return data


def report(data):
    print("seeds", len(data))
    for horizon in (0, 35):
        windows = [
            [
                i
                for i, (l, r) in enumerate(zip(c["L"], c["R"]), 1)
                if max(l, r) > horizon
            ]
            for c in data.values()
        ]
        latest = [min(w) for w in windows if w]
        print(
            "horizon",
            horizon,
            "seeds with escape",
            len(latest),
            "median lead among those",
            statistics.median(latest),
            "has a hole",
            sum(max(w) - min(w) + 1 > len(w) for w in windows if w),
        )
        print(
            "episodes with a one-direction-only choice",
            sum(
                any((l > horizon) != (r > horizon) for l, r in zip(c["L"], c["R"]))
                for c in data.values()
            ),
        )
        for i in [1, 3, 5, 7, 10, 14, 21, 28, 35]:
            outcomes = [
                (c["L"][i - 1] > horizon, c["R"][i - 1] > horizon)
                for c in data.values()
            ]
            print(i, *[outcomes.count(k) for k in [(0, 0), (1, 0), (0, 1), (1, 1)]])
    offsets = [x for c in data.values() for d in "LR" for x in c[d]]
    print(
        "initial saves",
        sum(x > 0 for x in offsets),
        "still alive",
        offsets.count(36),
        "died earlier",
        sum(x < 0 for x in offsets),
    )
    for seed, c in data.items():
        if seed < 10:
            print(
                seed,
                c["death"],
                *[
                    "".join("+" if x == 36 else "." if x > 0 else "-" for x in c[d])
                    for d in "LR"
                ],
            )


if __name__ == "__main__":
    report(read())
