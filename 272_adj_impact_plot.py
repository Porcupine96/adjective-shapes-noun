import pickle
import math
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from pathlib import Path
from collections import Counter
from scipy.stats import ttest_rel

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
DEFAULT_POOLING = 24

RESULTS_DIR = Path(__file__).parent / "results"
PLOTS_DIR = Path(__file__).parent / "plots"
DIAGNOSTIC_DIR = PLOTS_DIR / "diagnostic"

show_control: bool = False

PREDICTORS = ["with_adj", "adj_removed", "without_adj"]
CONTROL_PREDICTOR = "without_adj"
PREDICTOR_LABELS = {
    "with_adj": "adjective-present variant",
    "adj_removed": "adjective-removed variant",
    "without_adj": "ctx + noun (no adj)",
}
PREDICTOR_COLORS = {
    "with_adj": PALETTE["green"],
    "adj_removed": PALETTE["vermillion"],
    "without_adj": PALETTE["black"],
}
PREDICTOR_LINESTYLES = {
    "with_adj": "-",
    "adj_removed": "-",
    "without_adj": (0, (1.5, 1.5)),
}

SIGNIFICANCE_METHODS = ("uncorrected", "fdr_bh", "cluster")
DEFAULT_METHOD = "cluster"
SIGNIFICANCE_ALPHA = 0.05
CLUSTER_N_PERMUTATIONS = 1024
CLUSTER_SEED = 42
SIGNIFICANCE_LABELS = {
    "uncorrected": "p < 0.05 (paired t, uncorrected)",
    "fdr_bh": "FDR-BH q < 0.05",
    "cluster": "p < 0.05",
}
SIGNIFICANCE_COLOR = "0.5"
SIGNIFICANCE_FACE_ALPHA = 0.18


def results_path(subject, pooling):
    return RESULTS_DIR / f"272_adj_impact_{MODEL}_{pooling}_sub-{subject}.pkl"


def name_base(subject, pooling, method):
    return f"272_adj_impact_{MODEL}_{pooling}_sub-{subject}_{method}"


def _channel_averaged_diffs(scores_a, scores_b):
    """Returns array (n_samples, n_offsets) with n_samples = n_iter * n_folds."""
    a = scores_a.mean(axis=-1)
    b = scores_b.mean(axis=-1)
    n_iter, n_offsets, n_folds = a.shape
    diff = (a - b).transpose(0, 2, 1).reshape(n_iter * n_folds, n_offsets)
    return diff


def _bh_mask(p_values, q):
    p = np.asarray(p_values, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    thresholds = q * (np.arange(1, n + 1) / n)
    passed = ranked <= thresholds
    mask = np.zeros(n, dtype=bool)
    if passed.any():
        k_max = int(np.where(passed)[0].max())
        mask[order[: k_max + 1]] = True
    return mask


def _uncorrected_mask(diff):
    _, p = ttest_rel(diff, np.zeros_like(diff), axis=0)
    return np.asarray(p) < SIGNIFICANCE_ALPHA


def _cluster_mask(diff):
    from mne.stats import permutation_cluster_1samp_test

    _, clusters, cluster_p_values, _ = permutation_cluster_1samp_test(
        diff,
        n_permutations=CLUSTER_N_PERMUTATIONS,
        threshold=None,
        tail=0,
        seed=CLUSTER_SEED,
        out_type="indices",
        verbose=False,
    )
    mask = np.zeros(diff.shape[1], dtype=bool)
    for cluster, p in zip(clusters, cluster_p_values):
        if p < SIGNIFICANCE_ALPHA:
            idx = cluster[0] if isinstance(cluster, tuple) else cluster
            mask[np.asarray(idx)] = True
    return mask


def compute_significance_mask(scores_a, scores_b, method):
    diff = _channel_averaged_diffs(scores_a, scores_b)
    if method == "uncorrected":
        return _uncorrected_mask(diff)
    if method == "fdr_bh":
        _, p = ttest_rel(diff, np.zeros_like(diff), axis=0)
        return _bh_mask(p, SIGNIFICANCE_ALPHA)
    if method == "cluster":
        return _cluster_mask(diff)
    raise ValueError(f"Unknown significance method: {method!r}")


def _significant_runs(mask):
    runs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def shade_significance(ax, shifts_ms, mask, label_text, show_label=True):
    if mask is None:
        return
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return
    step = float(shifts_ms[1] - shifts_ms[0]) if len(shifts_ms) > 1 else 0.0
    half = 0.5 * step
    first = True
    for start, end in _significant_runs(mask):
        ax.axvspan(
            shifts_ms[start] - half,
            shifts_ms[end] + half,
            color=SIGNIFICANCE_COLOR,
            alpha=SIGNIFICANCE_FACE_ALPHA,
            linewidth=0,
            zorder=0,
            label=label_text if (show_label and first) else None,
        )
        first = False


def plot_correlation(ax, results, shifts_ms, mask, label_text, show_legend=True):
    add_zero_line(ax)
    add_onset_line(ax)
    shade_significance(ax, shifts_ms, mask, label_text)
    for i, key in enumerate(PREDICTORS):
        if not show_control and key == CONTROL_PREDICTOR:
            continue
        ax.plot(
            shifts_ms,
            results[:, i],
            color=PREDICTOR_COLORS[key],
            linestyle=PREDICTOR_LINESTYLES[key],
            label=PREDICTOR_LABELS[key],
        )
    ax.set_xlabel("Time relative to noun onset (ms)")
    ax.set_ylabel("Pearson correlation")
    ax.xaxis.set_major_locator(MultipleLocator(200))
    if show_legend:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            borderaxespad=0,
        )


def plot_correlation_all_subjects(per_subject, label_text):
    """per_subject: dict subject -> (results, shifts_ms, mask). Returns the figure."""
    n = len(per_subject)
    fig, axes = plt.subplots(
        n,
        1,
        figsize=figsize("full", aspect=0.4 * n),
        sharex=True,
        constrained_layout=True,
    )
    if n == 1:
        axes = [axes]

    for idx, (ax, (subject, (results, shifts_ms, mask))) in enumerate(
        zip(axes, per_subject.items())
    ):
        add_zero_line(ax)
        add_onset_line(ax)
        shade_significance(ax, shifts_ms, mask, label_text, show_label=(idx == 0))
        for i, key in enumerate(PREDICTORS):
            if not show_control and key == CONTROL_PREDICTOR:
                continue
            ax.plot(
                shifts_ms,
                results[:, i],
                color=PREDICTOR_COLORS[key],
                linestyle=PREDICTOR_LINESTYLES[key],
                label=PREDICTOR_LABELS[key] if idx == 0 else None,
            )
        ax.set_title(f"Subject {subject}")
        ax.set_ylabel("Pearson correlation")
        ax.set_xlabel("Time relative to noun onset (ms)")
        ax.xaxis.set_major_locator(MultipleLocator(200))
        ax.tick_params(labelbottom=True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
    )
    return fig


def _to_numpy(arr):
    if hasattr(arr, "cpu"):
        arr = arr.cpu().numpy()
    return np.asarray(arr)


def _flatten_offset_alphas(alphas_iter):
    """alphas_iter: list (per iter) of list (per offset) of list (per fold) of array (per channel).

    Returns array (n_offsets, n_iter * n_folds, n_channels).
    """
    n_iter = len(alphas_iter)
    n_offsets = len(alphas_iter[0])
    per_offset = []
    for o in range(n_offsets):
        folds = [_to_numpy(arr) for it in range(n_iter) for arr in alphas_iter[it][o]]
        per_offset.append(np.stack(folds))
    return np.stack(per_offset)


def plot_alpha_per_offset(ax, flat_alphas, shifts_ms):
    most_common = [
        Counter(flat_alphas[o].ravel().tolist()).most_common(1)[0][0]
        for o in range(flat_alphas.shape[0])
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
    ax.set_xlabel("Time relative to noun onset (ms)")
    ax.set_ylabel(r"$\log_{10}(\alpha)$, mode across folds")
    ax.xaxis.set_major_locator(MultipleLocator(200))


def plot_alpha_summary_hist(ax, flat_alphas):
    ax.hist(np.log10(flat_alphas.ravel()), bins=30, color=PALETTE["blue"], edgecolor="white", linewidth=0.4)
    ax.set_xlabel(r"$\log_{10}(\alpha)$")
    ax.set_ylabel("Count")


def plot_alpha_histograms_grid(fig, flat_alphas):
    """Per-channel grid of alpha histograms (diagnostic only)."""
    pooled = flat_alphas.reshape(-1, flat_alphas.shape[-1])
    n_channels = pooled.shape[1]

    n_cols = 4
    n_rows = math.ceil(n_channels / n_cols)
    fig.set_size_inches(figsize("full")[0], 1.4 * n_rows)
    axes = fig.subplots(n_rows, n_cols).flatten()

    for i in range(n_channels):
        axes[i].hist(np.log10(pooled[:, i]), bins=20, color=PALETTE["blue"], edgecolor="white", linewidth=0.3)
        axes[i].set_title(f"Ch {i}", fontsize=7)
        axes[i].tick_params(labelsize=6)
        if i % n_cols == 0:
            axes[i].set_ylabel("Count", fontsize=7)
        if i >= n_channels - n_cols:
            axes[i].set_xlabel(r"$\log_{10}(\alpha)$", fontsize=7)

    for i in range(n_channels, len(axes)):
        axes[i].set_visible(False)


def plot_combined(results, flat_alphas, shifts_ms, mask, label_text):
    fig = plt.figure(figsize=figsize("full", aspect=1.1), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 1.0, 1.0])

    ax_corr = fig.add_subplot(gs[0])
    plot_correlation(ax_corr, results, shifts_ms, mask, label_text, show_legend=False)
    handles, labels = ax_corr.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
    )

    ax_alpha = fig.add_subplot(gs[1], sharex=ax_corr)
    plot_alpha_per_offset(ax_alpha, flat_alphas, shifts_ms)
    ax_corr.tick_params(labelbottom=False)
    ax_corr.set_xlabel("")

    ax_hist = fig.add_subplot(gs[2])
    plot_alpha_summary_hist(ax_hist, flat_alphas)

    for ax, label in zip([ax_corr, ax_alpha, ax_hist], ["A", "B", "C"]):
        ax.text(-0.08, 1.02, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

    return fig


def render_subject(subject, pooling, method):
    path = results_path(subject, pooling)
    if not path.exists():
        print(f"  [skip] no results pickle for subject {subject} ({path.name})")
        return None

    with open(path, "rb") as f:
        payload = pickle.load(f)

    results = payload["results"]
    shifts_ms = payload["shifts_ms"]
    base = name_base(subject, pooling, method)
    label_text = SIGNIFICANCE_LABELS[method]

    mask = compute_significance_mask(
        payload["scores"]["with_adj"], payload["scores"]["adj_removed"], method
    )

    fig, ax = plt.subplots(figsize=figsize("full", aspect=0.5), constrained_layout=True)
    plot_correlation(ax, results, shifts_ms, mask, label_text)
    save_figure(fig, base, PLOTS_DIR)
    plt.close(fig)

    if not payload["fix_alpha"]:
        flat_alphas = _flatten_offset_alphas(payload["alphas"])

        fig, ax = plt.subplots(figsize=figsize("full", aspect=0.4))
        plot_alpha_per_offset(ax, flat_alphas, shifts_ms)
        save_figure(fig, f"{base}_alpha_per_offset", DIAGNOSTIC_DIR)
        plt.close(fig)

        fig = plt.figure()
        plot_alpha_histograms_grid(fig, flat_alphas)
        fig.tight_layout()
        save_figure(fig, f"{base}_alpha_hist", DIAGNOSTIC_DIR)
        plt.close(fig)

        fig = plot_combined(results, flat_alphas, shifts_ms, mask, label_text)
        save_figure(fig, f"{base}_combined", DIAGNOSTIC_DIR)
        plt.close(fig)

    print(f"  [done] subject {subject} ({method})")
    return results, shifts_ms, mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooling", type=int, default=DEFAULT_POOLING)
    parser.add_argument("--method", choices=SIGNIFICANCE_METHODS, default=DEFAULT_METHOD)
    args = parser.parse_args()
    pooling = args.pooling
    method = args.method
    label_text = SIGNIFICANCE_LABELS[method]

    use_thesis_style()
    PLOTS_DIR.mkdir(exist_ok=True)
    DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)

    per_subject = {}
    for subject in SUBJECTS:
        rendered = render_subject(subject, pooling, method)
        if rendered is not None:
            per_subject[subject] = rendered

    if len(per_subject) >= 2:
        fig = plot_correlation_all_subjects(per_subject, label_text)
        save_figure(
            fig,
            f"272_adj_impact_{MODEL}_{pooling}_all_subjects_{method}",
            PLOTS_DIR,
        )
        plt.close(fig)
        print(f"  [done] cross-subject side-by-side ({len(per_subject)} subjects, {method})")

    print(f"Wrote thesis figures to {PLOTS_DIR}")
    print(f"Wrote diagnostic figures to {DIAGNOSTIC_DIR}")
