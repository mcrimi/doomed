"""Pack the playable archive and the standalone arcade into a single offline page."""

import base64
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "play"


def pack():
    # Group by engine seed and projectile speed. Positive screen motion is right,
    # so negate the recorded y component. Keep all nine speeds for inspection.
    groups = {}
    with (ROOT / "velocity/choices.csv").open() as fp:
        for row in csv.DictReader(fp):
            key = int(row["seed"]), int(row["speed"])
            drift = -int(row["v"])
            coords = (
                416 + float(row["shot_x"]),
                384 - float(row["shot_y"]),
                float(row["rel_x"]),
                -float(row["rel_y"]) - float(row["vy"]),
            )
            shot, states = groups.setdefault(key, (coords, {}))
            if max(abs(x - y) for x, y in zip(shot, coords)) > 0.01 or drift in states:
                raise ValueError("Mismatched fork")
            if row["jepa"] not in ("L", "R") or row["lead"] != "7":
                raise ValueError("Unexpected decision")
            states[drift] = str(
                int(row["left"]) + 2 * int(row["right"]) + 4 * (row["jepa"] == "R")
            )
    return [
        [seed, speed, *(round(x, 4) for x in shot), "".join(s[v] for v in range(-4, 5))]
        for (seed, speed), (shot, s) in groups.items()
    ]


def build():
    page = (SRC / "template.html").read_text()
    for f in sorted(SRC.glob("*.woff2")):
        page = page.replace(
            f.name,
            "data:font/woff2;base64," + base64.b64encode(f.read_bytes()).decode(),
        )
    licenses = "\n".join(f.read_text() for f in sorted(SRC.glob("*-LICENSE")))
    page = page.replace("/* FONT_LICENSES */", "/*\n" + licenses + "*/")
    page = page.replace("/* STYLE */", (SRC / "style.css").read_text())
    page = page.replace("/* ARCHIVE */", json.dumps(pack(), separators=(",", ":")))
    for script in ("art", "game"):
        page = page.replace(f"/* {script} */", (SRC / f"{script}.js").read_text())
    return page


if __name__ == "__main__":
    (ROOT / "play.html").write_text(build())
