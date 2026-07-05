"""Shared plotting helpers for thesis figures.

Use `use_thesis_style()` at the top of every plot script. Use `figsize()` to get
sizes that match the thesis textwidth, `save_figure()` to write a PNG, and the
reference-line helpers for time-locked plots.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

# Measured from \the\textwidth in the thesis preamble.
# A4 with 2.5 cm margins ≈ 16 cm ≈ 6.3 in. Adjust if your geometry differs.
THESIS_TEXTWIDTH_IN = 6.3
THESIS_HALFWIDTH_IN = 3.1

# Okabe–Ito colorblind-safe palette. Bind colors to *concepts* across plots so
# the reader recognizes them: e.g. always use BLUE for "Context + Adj + Noun".
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}

_STYLE_PATH = Path(__file__).parent / "thesis_style.mplstyle"


def use_thesis_style():
    # Seaborn establishes a clean paper-context baseline; the mplstyle file
    # then overrides specific properties (font family, sizes, spines, grid).
    sns.set_theme(context="paper", style="ticks", font="serif")
    plt.style.use(_STYLE_PATH)
    sns.set_palette(list(PALETTE.values()))


def figsize(width="full", aspect=0.62):
    w = THESIS_TEXTWIDTH_IN if width == "full" else THESIS_HALFWIDTH_IN
    return (w, w * aspect)


def add_onset_line(ax, x=0, label=None):
    ax.axvline(x, color="0.35", lw=0.8, ls="--", zorder=0, label=label)


def add_zero_line(ax, y=0):
    ax.axhline(y, color="0.35", lw=0.5, zorder=0)


def save_figure(fig, name, plots_dir, formats=("png",)):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = plots_dir / f"{name}.{fmt}"
        fig.savefig(path)
        paths.append(path)
    return paths
