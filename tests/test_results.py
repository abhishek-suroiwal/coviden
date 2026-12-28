"""The recorded results must agree with the notebooks and with the dissertation."""

import json
import re
from pathlib import Path

import pytest

from coviden import CLASSES, networks, recorded
from coviden.pipelines.report.nodes import draw_charts, make_table

REPO = Path(__file__).resolve().parent.parent
NOTEBOOKS = REPO / "notebooks" / "2020"
RECORDED = json.loads((REPO / "results" / "2020" / "recorded.json").read_text("utf-8"))
SYSTEMS = [(g, n) for g in ("networks", "voting", "stacking") for n in RECORDED[g]]

# Slips in Table II of the dissertation, explained in docs/results.md.
KNOWN_SLIPS = {
    ("networks", "NASNetMobile", "normal"),
    ("networks", "NASNetMobile", "pneumonia"),
    ("networks", "Xception", "normal"),
}


def notebook(group: str, name: str) -> Path:
    if group == "networks":
        pattern = re.compile(rf"{name}[-_]balanced\.ipynb", re.IGNORECASE)
        return next(p for p in (NOTEBOOKS / "ensemble_members").iterdir() if pattern.match(p.name))
    stem = "Ensemble_" if group == "voting" else "Ensemble-meta-"
    return NOTEBOOKS / group / f"{stem}{name}.ipynb"


def printed_matrices(path: Path) -> list[list[list[int]]]:
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    text = "\n".join("".join(o.get("text", [])) for c in cells for o in c.get("outputs", []))
    row = r"\[\s*(\d+)\s+(\d+)\s+(\d+)\s*\]"
    found = re.findall(rf"\[{row}\s*{row}\s*{row}\]", text)
    return [[[int(v) for v in m[i : i + 3]] for i in (0, 3, 6)] for m in found]


def test_every_system_is_there():
    assert set(RECORDED["networks"]) == set(networks.NETWORKS)
    for method in networks.METHODS:
        assert [int(n) for n in RECORDED[method]] == list(networks.ENSEMBLE_SIZES)


@pytest.mark.parametrize(("group", "name"), SYSTEMS)
def test_matrix_matches_the_notebook_output(group, name):
    assert RECORDED[group][name]["matrix"] in printed_matrices(notebook(group, name))


def test_scores_match_the_dissertation_tables():
    rows = {r["name"]: r for r in recorded.rows(RECORDED)}
    differs = set()
    for group, name in SYSTEMS:
        row = rows[name if group == "networks" else f"{group} {name}"]
        printed = RECORDED[group][name]["dissertation"]
        assert row["overall"] * 100 == pytest.approx(printed["overall"], abs=0.1), name
        for c in CLASSES:
            if abs(row[c] * 100 - printed[c]) > 1:
                differs.add((group, name, c))
    assert differs == KNOWN_SLIPS


def test_coviden_is_the_most_even_system():
    rows = recorded.rows(RECORDED)
    assert min(rows, key=lambda r: r["gap"])["coviden"]
    assert sum(r["coviden"] for r in rows) == 1


def test_the_docs_hold_the_computed_table():
    assert make_table(RECORDED) in (REPO / "docs" / "results.md").read_text(encoding="utf-8")


def test_the_readme_charts_are_drawn_for_light_and_dark():
    light, dark = draw_charts(RECORDED)
    assert light.startswith("<?xml") and "#ffffff" in light and "#191919" in dark
