"""Generate workflow and graphical-abstract figures for the manuscript."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _box(ax, xy, text, width=2.4, height=0.75, fc="#E8F1FB", ec="#1F4E79"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        linewidth=1.4,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9, wrap=True)


def _arrow(ax, start, end):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.2,
        color="#444444",
    )
    ax.add_patch(arr)


def make_workflow_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    ax.text(6, 4.7, "Survey-weighted temporal validation framework", ha="center", fontsize=13, fontweight="bold")

    _box(ax, (0.4, 3.5), "BDHS 2014\nTrain", fc="#FFF2CC")
    _box(ax, (3.2, 3.5), "BDHS 2017--18\nValidation", fc="#FFF2CC")
    _box(ax, (6.0, 3.5), "BDHS 2022\nLocked test", fc="#FCE4D6")
    _arrow(ax, (2.8, 3.9), (3.2, 3.9))
    _arrow(ax, (5.6, 3.9), (6.0, 3.9))

    _box(ax, (0.4, 1.8), "Preprocess +\nfeature selection", width=2.6)
    _box(ax, (3.2, 1.8), "Survey-weighted\nmodel + calibration", width=2.8)
    _box(ax, (6.4, 1.8), "Discrimination,\ncalibration, DCA", width=2.8)
    _box(ax, (9.4, 1.8), "Explainability +\npolicy translation", width=2.4, fc="#E2F0D9")

    _arrow(ax, (1.7, 3.5), (1.7, 2.55))
    _arrow(ax, (4.6, 3.5), (4.6, 2.55))
    _arrow(ax, (7.8, 3.5), (7.8, 2.55))
    _arrow(ax, (3.1, 2.15), (3.2, 2.15))
    _arrow(ax, (6.1, 2.15), (6.4, 2.15))
    _arrow(ax, (9.2, 2.15), (9.4, 2.15))

    ax.text(
        6,
        0.45,
        "Survey weights (v005), PSU clustering (v021), and validation-only tuning preserved throughout",
        ha="center",
        fontsize=9,
        color="#333333",
    )

    out = OUT_DIR / "workflow_diagram.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def make_graphical_abstract() -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    ax.text(
        5,
        4.55,
        "Survey-weighted U5M risk stratification in Bangladesh DHS",
        ha="center",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        5,
        4.05,
        "Primary output: population prioritization, not individual screening (PPV = 7.4%)",
        ha="center",
        fontsize=9.5,
        color="#555555",
    )

    panels = [
        (0.5, 1.8, "Input", "BDHS child recode\n2014 / 2017--18 / 2022", "#E8F1FB"),
        (3.0, 1.8, "Framework", "Survey-weighted ML +\ntemporal validation", "#FFF2CC"),
        (5.5, 1.8, "Performance", "ROC-AUC 0.834\nPR-AUC 0.253", "#E2F0D9"),
        (8.0, 1.8, "Use", "Household/area\noutreach prioritization", "#FCE4D6"),
    ]
    for x, y, title, body, color in panels:
        _box(ax, (x, y), f"{title}\n{body}", width=2.1, height=1.35, fc=color)
    for x in (2.6, 5.1, 7.6):
        _arrow(ax, (x, 2.45), (x + 0.35, 2.45))

    ax.text(
        5,
        0.55,
        "Calibrated probabilities are primary; CRSS is a secondary policy-communication layer",
        ha="center",
        fontsize=9,
        color="#333333",
    )

    out = OUT_DIR / "graphical_abstract.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    paths = [make_workflow_diagram(), make_graphical_abstract()]
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
