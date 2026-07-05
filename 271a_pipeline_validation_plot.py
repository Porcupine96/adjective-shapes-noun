import pickle
import math
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from pathlib import Path
from collections import Counter

from plot_utils import (
    use_thesis_style,
    figsize,
    add_onset_line,
    add_zero_line,
    save_figure,
    PALETTE,
)

SUBJECTS = ["001", "002", "003"]
MODEL = "gpt2-xl"
POOLING = 24

RESULTS_DIR = Path(__file__).parent / "results"
PLOTS_DIR = Path(__file__).parent / "plots"
DIAGNOSTIC_DIR = PLOTS_DIR / "diagnostic"

SUBJECT_COLORS = {
    "001": PALETTE["blue"],
    "002": PALETTE["orange"],
    "003": PALETTE["green"],
}


def results_path(subject):
    return RESULTS_DIR / f"271a_pipeline_validation_{MODEL}_{POOLING}_sub-{subject}.pkl"


def name_base(subject):
    return f"271a_pipeline_validation_{MODEL}_{POOLING}_sub-{subject}"


def plot_correlation(ax, results, shifts_ms, color=None, label=None):
    add_zero_line(ax)
    add_onset_line(ax)
    ax.plot(shifts_ms, results[:, 0], color=color or PALETTE["blue"], label=label)
    ax.set_xlabel("Time relative to word onset (ms)")
    ax.set_ylabel("Pearson correlation")
    ax.xaxis.set_major_locator(MultipleLocator(500))


def plot_correlation_all_subjects(per_subject):
    """per_subject: dict subject -> (results, shifts_ms). Returns the figure."""
    n = len(per_subject)
    fig, axes = plt.subplots(
        1,
        n,
        figsize=figsize("full", aspect=0.35),
        sharey=True,
        constrained_layout=True,
    )
    if n == 1:
        axes = [axes]

    for ax, (subject, (results, shifts_ms)) in zip(axes, per_subject.items()):
        add_zero_line(ax)
        add_onset_line(ax)
        ax.plot(shifts_ms, results[:, 0], color=PALETTE["blue"])
        ax.set_title(f"Subject {subject}")
        ax.xaxis.set_major_locator(MultipleLocator(1000))

    axes[0].set_ylabel("Pearson correlation")
    fig.supxlabel("Time relative to word onset (ms)")
    return fig


def _flatten_offset_alphas(offset_alphas):
    """offset_alphas: list (per offset) of list (per fold) of array (per channel).

    Returns array (n_offsets, n_folds, n_channels).
    """
    return np.array([np.stack(fold_alphas) for fold_alphas in offset_alphas])


def plot_alpha_per_offset(ax, offset_alphas, shifts_ms):
    most_common = [
        Counter([a for fold_alpha in offset_alpha for a in fold_alpha]).most_common(1)[0][0]
        for offset_alpha in offset_alphas
    ]
    bar_width = (shifts_ms[1] - shifts_ms[0]) * 0.9 if len(shifts_ms) > 1 else 10
    add_onset_line(ax)
    ax.bar(
        shifts_ms,
        np.log10(most_common),
        width=bar_width,
        color=PALETTE["blue"],
        edgecolor="none",
        alpha=0.85,
    )
    ax.set_xlabel("Time relative to word onset (ms)")
    ax.set_ylabel(r"$\log_{10}(\alpha)$, mode across folds")
    ax.xaxis.set_major_locator(MultipleLocator(500))


def plot_alpha_summary_hist(ax, offset_alphas):
    """Single histogram pooling alphas across all offsets, folds, channels."""
    all_alphas = _flatten_offset_alphas(offset_alphas).ravel()
    ax.hist(np.log10(all_alphas), bins=30, color=PALETTE["blue"], edgecolor="white", linewidth=0.4)
    ax.set_xlabel(r"$\log_{10}(\alpha)$")
    ax.set_ylabel("Count")


def plot_alpha_histograms_grid(fig, offset_alphas):
    """Per-channel grid of alpha histograms (diagnostic only)."""
    all_alphas = _flatten_offset_alphas(offset_alphas)
    all_alphas = all_alphas.reshape(-1, all_alphas.shape[-1])
    n_channels = all_alphas.shape[1]

    n_cols = 4
    n_rows = math.ceil(n_channels / n_cols)
    fig.set_size_inches(figsize("full")[0], 1.4 * n_rows)
    axes = fig.subplots(n_rows, n_cols).flatten()

    for i in range(n_channels):
        axes[i].hist(np.log10(all_alphas[:, i]), bins=20, color=PALETTE["blue"], edgecolor="white", linewidth=0.3)
        axes[i].set_title(f"Ch {i}", fontsize=7)
        axes[i].tick_params(labelsize=6)
        if i % n_cols == 0:
            axes[i].set_ylabel("Count", fontsize=7)
        if i >= n_channels - n_cols:
            axes[i].set_xlabel(r"$\log_{10}(\alpha)$", fontsize=7)

    for i in range(n_channels, len(axes)):
        axes[i].set_visible(False)


def plot_combined(results, alphas_per_offset, shifts_ms):
    fig = plt.figure(figsize=figsize("full", aspect=1.1), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 1.0, 1.0])

    ax_corr = fig.add_subplot(gs[0])
    plot_correlation(ax_corr, results, shifts_ms)

    ax_alpha = fig.add_subplot(gs[1], sharex=ax_corr)
    plot_alpha_per_offset(ax_alpha, alphas_per_offset, shifts_ms)
    ax_corr.tick_params(labelbottom=False)
    ax_corr.set_xlabel("")

    ax_hist = fig.add_subplot(gs[2])
    plot_alpha_summary_hist(ax_hist, alphas_per_offset)

    for ax, label in zip([ax_corr, ax_alpha, ax_hist], ["A", "B", "C"]):
        ax.text(-0.08, 1.02, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    return fig


def render_subject(subject):
    path = results_path(subject)
    if not path.exists():
        print(f"  [skip] no results pickle for subject {subject} ({path.name})")
        return None

    with open(path, "rb") as f:
        payload = pickle.load(f)

    results = payload["results"]
    alphas = payload["alphas"]
    shifts_ms = payload["shifts_ms"]

    # Each entry of `alphas` is [[fold_alphas, ...]] (one extra wrapping list);
    # unwrap it to get per-offset list of fold-arrays.
    alphas_per_offset = [offset_alpha[0] for offset_alpha in alphas]
    base = name_base(subject)
    color = SUBJECT_COLORS.get(subject, PALETTE["blue"])

    # 1. Thesis figure: correlation curve only.
    fig, ax = plt.subplots(figsize=figsize("full", aspect=0.5))
    plot_correlation(ax, results, shifts_ms, color=color)
    save_figure(fig, base, PLOTS_DIR)
    plt.close(fig)

    if not payload["fix_alpha"]:
        # 2. Diagnostic: alpha per offset.
        fig, ax = plt.subplots(figsize=figsize("full", aspect=0.4))
        plot_alpha_per_offset(ax, alphas_per_offset, shifts_ms)
        save_figure(fig, f"{base}_alpha_per_offset", DIAGNOSTIC_DIR)
        plt.close(fig)

        # 3. Diagnostic: per-channel histograms grid.
        fig = plt.figure()
        plot_alpha_histograms_grid(fig, alphas_per_offset)
        fig.tight_layout()
        save_figure(fig, f"{base}_alpha_hist", DIAGNOSTIC_DIR)
        plt.close(fig)

        # 4. Diagnostic: combined three-panel overview.
        fig = plot_combined(results, alphas_per_offset, shifts_ms)
        save_figure(fig, f"{base}_combined", DIAGNOSTIC_DIR)
        plt.close(fig)

    print(f"  [done] subject {subject}")
    return results, shifts_ms


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooling", type=int, default=POOLING)
    args = parser.parse_args()

    POOLING = args.pooling

    use_thesis_style()
    PLOTS_DIR.mkdir(exist_ok=True)
    DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)

    per_subject = {}
    for subject in SUBJECTS:
        rendered = render_subject(subject)
        if rendered is not None:
            per_subject[subject] = rendered

    if len(per_subject) >= 2:
        fig = plot_correlation_all_subjects(per_subject)
        save_figure(
            fig,
            f"271a_pipeline_validation_{MODEL}_{POOLING}_all_subjects",
            PLOTS_DIR,
        )
        plt.close(fig)
        print(f"  [done] cross-subject side-by-side ({len(per_subject)} subjects)")

    print(f"Wrote thesis figures to {PLOTS_DIR}")
    print(f"Wrote diagnostic figures to {DIAGNOSTIC_DIR}")
