"""Turn the results recorded in 2020 into the table and the README chart."""

import io

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

from ... import recorded


def make_table(recorded_2020: dict) -> str:
    return recorded.as_markdown(recorded.rows(recorded_2020)) + "\n"


THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "soft": "#666666", "grid": "#e7e7e7",
        "networks": "#257de0", "voting": "#f47230", "stacking": "#00b894",
    },
    "dark": {
        "surface": "#191919", "ink": "#efefef", "soft": "#9c9c9c", "grid": "#303030",
        "networks": "#338ced", "voting": "#e76624", "stacking": "#00a888",
    },
}  # fmt: skip
GROUPS = {
    "networks": ("Single network", "o"),
    "voting": ("Voting ensemble", "s"),
    "stacking": ("Stacking ensemble", "D"),
}
# Only the points the README talks about are named: (x offset, y offset, alignment).
LABELS = {
    "stacking 5": (-11, -4, "right"),
    "stacking 15": (10, 4, "left"),
    "VGG19": (11, -4, "left"),
    "VGG16": (11, -4, "left"),
    "MobileNetV2": (11, -4, "left"),
    "DenseNet169": (11, -4, "left"),
}


def _draw(table: list[dict], theme: str) -> str:
    c = THEMES[theme]
    fig, ax = plt.subplots(figsize=(8.4, 5.0), facecolor=c["surface"])
    ax.set_facecolor(c["surface"])
    for group, (label, marker) in GROUPS.items():
        points = [r for r in table if r["group"] == group]
        ax.scatter(
            [r["overall"] * 100 for r in points],
            [r["COVID-19"] * 100 for r in points],
            s=74, marker=marker, color=c[group], edgecolor=c["surface"], linewidth=1.6,
            label=label, zorder=3,
        )  # fmt: skip
    for r in table:
        if r["name"] in LABELS:
            dx, dy, align = LABELS[r["name"]]
            ax.annotate(
                "COVIDEn (stacking 5)" if r["coviden"] else r["name"].capitalize()
                if r["group"] != "networks" else r["name"],
                (r["overall"] * 100, r["COVID-19"] * 100), (dx, dy),
                textcoords="offset points", ha=align, fontsize=10.5, color=c["ink"],
                fontweight="bold" if r["coviden"] else "normal",
            )  # fmt: skip
    ax.set_xlim(72, 93.5)
    ax.set_xticks([75, 80, 85, 90])
    ax.set_ylim(53, 97)
    ax.set_xlabel("All test images classified correctly (%)", color=c["soft"], fontsize=10.5)
    ax.set_ylabel("COVID-19 images found (%)", color=c["soft"], fontsize=10.5)
    ax.tick_params(colors=c["soft"], length=0)
    ax.grid(color=c["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        loc="lower left", frameon=False, labelcolor=c["ink"], fontsize=10.5, handletextpad=0.3
    )
    fig.tight_layout()
    svg = io.StringIO()
    fig.savefig(svg, format="svg", facecolor=c["surface"], metadata={"Date": None})
    plt.close(fig)
    return "\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n"


def draw_charts(recorded_2020: dict) -> tuple[str, str]:
    """The README chart for light and dark pages, as SVG text."""
    style = {"svg.hashsalt": "coviden", "font.family": ["Helvetica", "Arial", "DejaVu Sans"]}
    table = recorded.rows(recorded_2020)
    with matplotlib.rc_context(style):
        return _draw(table, "light"), _draw(table, "dark")
