"""The results recorded in 2020, worked out again from their confusion matrices.

results/recorded.json holds the 25 matrices printed by the 2020 notebooks and
the figures printed in the dissertation (Tables II and III). Nothing is
retrained here.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import CLASSES
from .metrics import score

RECORDED = Path("results/recorded.json")
CHOSEN = ("stacking", "5")  # the ensemble the dissertation proposes as COVIDEn


def load(path: str | Path = RECORDED) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run this from the top of the repository.")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(recorded: dict) -> list[dict]:
    """One row per system, best overall accuracy first inside each group."""
    out = []
    for group in ("networks", "voting", "stacking"):
        found = []
        for name, entry in recorded[group].items():
            s = score(entry["matrix"])
            recalls = [s["per_class"][c]["recall"] for c in CLASSES]
            found.append(
                {
                    "group": group,
                    "name": name if group == "networks" else f"{group} {name}",
                    "coviden": (group, name) == CHOSEN,
                    "overall": s["accuracy"],
                    **dict(zip(CLASSES, recalls, strict=True)),
                    "gap": max(recalls) - min(recalls),
                }
            )
        out += sorted(found, key=lambda r: -r["overall"])
    return out


def as_markdown(table: list[dict]) -> str:
    lines = [
        "| System | Overall | Normal | Pneumonia | COVID-19 | Gap between classes |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for r in table:
        name = f"**{r['name']} (COVIDEn)**" if r["coviden"] else r["name"]
        cells = [f"{r[k]:.1%}" for k in ("overall", *CLASSES)] + [f"{r['gap'] * 100:.0f} points"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
