"""Plot the source-native three-predictor adjective-influence analysis.

Reads pickles produced by `273_adj_impact_source_native.py`
(per-source ridge with 10 no_adj resampling iterations × 30 folds) and renders,
per subject:

- Brain maps of the (with_adj - adj_removed) source-space contrast (Δr) per
  time window, with a sequential brain map of the with_adj condition (raw r)
  alongside.
- ROI time courses for left-hemisphere language parcels (DKT atlas), one panel
  per ROI, shaded with the time indices where a source-wide spatio-temporal
  cluster test finds a significant paired contrast and at least one source in
  the cluster belongs to that ROI.

Across subjects it also renders a single aggregate 6 (ROI) × 3 (subject) grid of
the same with_adj / adj_removed ROI time courses (rows = ROIs, columns =
subjects, y-axis shared per row).

Cluster test mirrors `273_adj_impact_source_native_plot.py`:
`mne.stats.spatio_temporal_cluster_test([diff], adjacency=...,
stat_fun=ttest_1samp_no_p, ...)` on Fisher-z paired (iter × fold) differences.

The third predictor (`without_adj`) is intentionally not plotted — it lives in
the saved pickle but is dropped here per analysis decision.

Requires a local copy of the FreeSurfer/fastsurfer `subjects_dir` (rsync
`fastsurfer/sub-{S}/{label,surf}` from the cluster).
"""

import argparse
import io
import pickle
import pyvista
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import scipy.stats
from mne.stats import (
    permutation_cluster_1samp_test,
    spatio_temporal_cluster_test,
    ttest_1samp_no_p,
)

from plot_utils import (
    PALETTE,
    add_onset_line,
    add_zero_line,
    figsize,
    save_figure,
    use_thesis_style,
)

mne.viz.set_3d_backend("pyvistaqt")
mne.viz.set_3d_options(antialias=True)

SUBJECTS = ["001", "002", "003"]
MODEL = "gpt2-xl"
DEFAULT_POOLING = 24

WINDOWS_MS = [
    (-100, 0),
    (0, 100),
    (100, 200),
    (200, 300),
    (300, 400),
    (400, 500),
    (500, 600),
    (600, 700),
]

ROIS_LH = [
    "superiortemporal-lh",
    "middletemporal-lh",
    "parsopercularis-lh",
    "parstriangularis-lh",
    "inferiorparietal-lh",
    "supramarginal-lh",
]

ROI_SHORT_NAMES = {
    "superiortemporal-lh": "STG",
    "middletemporal-lh": "MTG",
    "parsopercularis-lh": "IFG (op)",
    "parstriangularis-lh": "IFG (tri)",
    "inferiorparietal-lh": "IPL",
    "supramarginal-lh": "SMG",
}

RESULTS_DIR = Path(__file__).parent / "results"
PLOTS_DIR = Path(__file__).parent / "plots"
SUBJECTS_DIR = Path(__file__).parent / "fastsurfer"

SUBJECT_COLORS = {
    "001": PALETTE["blue"],
    "002": PALETTE["orange"],
    "003": PALETTE["green"],
}

CLUSTER_METHODS = ("roi_temporal", "roi_spatio_temporal", "spatio_temporal")
CLUSTER_METHOD = "roi_temporal"
# CLUSTER_METHOD = "roi_spatio_temporal"
# CLUSTER_METHOD = "spatio_temporal"

CLUSTER_N_PERMUTATIONS = 1024
CLUSTER_SEED = 42
CLUSTER_FORM_P = 0.001
CLUSTER_SIG_ALPHA = 0.05
HAT_SIGMA = 0.001

SIGNIFICANCE_COLOR = "0.5"
SIGNIFICANCE_FACE_ALPHA = 0.18

WITH_ADJ_COLORMAP = "Reds"
CONTRAST_COLORMAP = "RdBu_r"

# Fixed symmetric scale for the Δr contrast brain maps so they are comparable
# across subjects and windows.
CONTRAST_CLIM_ABS = 0.05

RENDER_ADJ_REMOVED_BRAIN = False


class _CPUUnpickler(pickle.Unpickler):
    """Unpickle CUDA torch tensors onto CPU. The compute script saved
    himalaya's `best_alphas_` as CUDA tensors; this lets us load those legacy
    pickles on CPU-only machines without re-running."""

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            import torch

            return lambda b: torch.load(
                io.BytesIO(b), map_location="cpu", weights_only=False
            )
        return super().find_class(module, name)


def results_path(subject, pooling):
    return (
        RESULTS_DIR
        / f"273_adj_impact_source_native_{MODEL}_{pooling}_sub-{subject}.pkl"
    )


def name_base(subject, pooling):
    return f"273_adj_impact_source_native_{MODEL}_{pooling}_sub-{subject}"


def _flatten_iter_folds(scores):
    """(n_iter, n_offsets, n_folds, n_sources) -> (n_iter * n_folds, n_offsets, n_sources)."""
    n_iter, n_offsets, n_folds, n_sources = scores.shape
    return scores.transpose(0, 2, 1, 3).reshape(n_iter * n_folds, n_offsets, n_sources)


def fold_mean_r(scores):
    """Average per-fold correlations using Fisher r-to-z. scores: (folds, ...)."""
    return np.tanh(np.arctanh(np.clip(scores, -0.999999, 0.999999)).mean(axis=0))


def fold_mean_contrast(scores_a, scores_b):
    """Mean over folds of (z(a) - z(b)), back-transformed via tanh."""
    a = np.arctanh(np.clip(scores_a, -0.999999, 0.999999))
    b = np.arctanh(np.clip(scores_b, -0.999999, 0.999999))
    return np.tanh((a - b).mean(axis=0))


def paired_diff_z(scores_a, scores_b):
    """Fisher-z paired difference. Inputs: (n_folds, n_offsets, n_sources).
    Returns (n_folds, n_offsets, n_sources)."""
    a = np.arctanh(np.clip(scores_a, -0.999999, 0.999999))
    b = np.arctanh(np.clip(scores_b, -0.999999, 0.999999))
    return a - b


def run_cluster_test(diff, adjacency):
    df = diff.shape[0] - 1
    thr = scipy.stats.t.ppf(1 - CLUSTER_FORM_P / 2, df=df)
    stat_fun = partial(ttest_1samp_no_p, sigma=HAT_SIGMA)
    tmap, clusters, p_vals, _ = spatio_temporal_cluster_test(
        [diff],
        adjacency=adjacency,
        stat_fun=stat_fun,
        threshold=thr,
        tail=0,
        n_permutations=CLUSTER_N_PERMUTATIONS,
        seed=CLUSTER_SEED,
        out_type="indices",
        verbose=False,
    )
    return tmap, clusters, p_vals, thr


def roi_source_mask(label, vertices):
    """Boolean mask over the source-space vertex order (lh then rh)."""
    lh_v, rh_v = vertices
    hemi = label.hemi
    label_v = np.asarray(label.vertices)
    if hemi == "lh":
        mask_lh = np.isin(lh_v, label_v)
        mask_rh = np.zeros(len(rh_v), dtype=bool)
    elif hemi == "rh":
        mask_lh = np.zeros(len(lh_v), dtype=bool)
        mask_rh = np.isin(rh_v, label_v)
    else:
        raise ValueError(f"Unexpected label hemi: {hemi!r}")
    return np.concatenate([mask_lh, mask_rh])


def roi_temporal_mask(clusters, sig_idx, source_mask, n_offsets):
    """Time indices belonging to a significant cluster that touches any source
    in `source_mask`."""
    mask = np.zeros(n_offsets, dtype=bool)
    for i in sig_idx:
        time_idx, src_idx = clusters[i]
        if source_mask[np.unique(src_idx)].any():
            mask[np.unique(time_idx)] = True
    return mask


def roi_temporal_cluster_mask(diff, src_mask):
    """272-style 1-D temporal cluster test on the ROI-averaged paired diff.

    Averages `diff` (n_samples, n_offsets, n_sources) over the ROI's sources and
    clusters over time only (no spatial adjacency, no hat correction, auto t
    threshold from `CLUSTER_SIG_ALPHA`). Returns (mask_over_offsets, windows)
    where windows is a list of (time_idx, p_value)."""
    roi_diff = diff[:, :, src_mask].mean(axis=2)
    _, clusters, cluster_p_values, _ = permutation_cluster_1samp_test(
        roi_diff,
        n_permutations=CLUSTER_N_PERMUTATIONS,
        threshold=None,
        tail=0,
        seed=CLUSTER_SEED,
        out_type="indices",
        verbose=False,
    )
    mask = np.zeros(diff.shape[1], dtype=bool)
    windows = []
    for cluster, p in zip(clusters, cluster_p_values):
        idx = np.asarray(cluster[0] if isinstance(cluster, tuple) else cluster)
        windows.append((idx, float(p)))
        if p < CLUSTER_SIG_ALPHA:
            mask[idx] = True
    return mask, windows


def roi_spatio_temporal_cluster_mask(diff, src_mask, adjacency):
    """Spatio-temporal cluster test restricted to one ROI's sources.

    Slices `diff` (n_samples, n_offsets, n_sources) and the spatial `adjacency`
    to the ROI's sources, then clusters over (time × ROI-source) with the same
    forming threshold and hat correction as the whole-brain test. Returns
    (mask_over_offsets, windows) where windows is a list of (time_idx, p_value)."""
    roi_idx = np.where(src_mask)[0]
    roi_diff = diff[:, :, roi_idx]
    sub_adj = adjacency.tocsr()[roi_idx][:, roi_idx]
    _tmap, clusters, p_vals, _ = run_cluster_test(roi_diff, sub_adj)
    mask = np.zeros(diff.shape[1], dtype=bool)
    windows = []
    for (time_idx, _src_idx), p in zip(clusters, p_vals):
        t = np.unique(time_idx)
        windows.append((t, float(p)))
        if p < CLUSTER_SIG_ALPHA:
            mask[t] = True
    return mask, windows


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


def shade_significance(ax, shifts_ms, mask, label_text=None):
    if mask is None or not np.asarray(mask, dtype=bool).any():
        return
    step = float(shifts_ms[1] - shifts_ms[0]) if len(shifts_ms) > 1 else 0.0
    half = 0.5 * step
    first = True
    for start, end in _significant_runs(np.asarray(mask, dtype=bool)):
        ax.axvspan(
            shifts_ms[start] - half,
            shifts_ms[end] + half,
            color=SIGNIFICANCE_COLOR,
            alpha=SIGNIFICANCE_FACE_ALPHA,
            linewidth=0,
            zorder=0,
            label=label_text if first else None,
        )
        first = False


def write_cluster_report(
    path, clusters, p_vals, shifts_ms, t_threshold, label_overlaps
):
    """`label_overlaps`: dict roi_name -> (overlap_per_cluster: list[bool], n_sources_in_roi: int)."""
    lines = [
        f"Cluster-forming t-threshold: {t_threshold:.3f} (two-sided p < {CLUSTER_FORM_P})",
        f"Cluster-level alpha: {CLUSTER_SIG_ALPHA}",
        f"Permutations: {CLUSTER_N_PERMUTATIONS}",
        f"Total clusters: {len(clusters)}",
        "",
    ]
    if len(clusters) == 0:
        lines.append("No clusters found.")
    for i, ((time_idx, src_idx), p) in enumerate(zip(clusters, p_vals)):
        time_idx = np.unique(time_idx)
        src_idx = np.unique(src_idx)
        t0 = shifts_ms[time_idx[0]]
        t1 = shifts_ms[time_idx[-1]]
        marker = "*" if p < CLUSTER_SIG_ALPHA else " "
        rois_hit = [r for r, (overlaps, _) in label_overlaps.items() if overlaps[i]]
        roi_text = (
            ", ".join(
                [ROI_SHORT_NAMES[r] if r in ROI_SHORT_NAMES else r for r in rois_hit]
            )
            if rois_hit
            else "—"
        )
        lines.append(
            f"[{marker}] Cluster {i:2d}  p={p:.4f}  "
            f"t={t0:6.0f}..{t1:6.0f} ms  "
            f"({len(src_idx)} sources)  ROIs: {roi_text}"
        )
    path.write_text("\n".join(lines) + "\n")


def write_roi_temporal_report(path, windows_by_roi, shifts_ms, header_lines):
    """`windows_by_roi`: dict roi_name -> list of (time_idx, p_value)."""
    lines = list(header_lines) + [""]
    for roi_name in ROIS_LH:
        if roi_name not in windows_by_roi:
            continue
        short = ROI_SHORT_NAMES.get(roi_name, roi_name)
        windows = windows_by_roi[roi_name]
        n_sig = sum(1 for _, p in windows if p < CLUSTER_SIG_ALPHA)
        lines.append(
            f"{short} ({roi_name}): {len(windows)} clusters, {n_sig} significant"
        )
        for idx, p in windows:
            marker = "*" if p < CLUSTER_SIG_ALPHA else " "
            t0 = shifts_ms[idx[0]]
            t1 = shifts_ms[idx[-1]]
            lines.append(f"  [{marker}] p={p:.4f}  t={t0:6.0f}..{t1:6.0f} ms")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def make_stc(data_t_x_s, vertices, subject, tmin, tstep):
    """Wrap a (n_offsets, n_sources) array as a SourceEstimate (sources × time)."""
    return mne.SourceEstimate(
        data_t_x_s.T,
        vertices=vertices,
        tmin=tmin,
        tstep=tstep,
        subject=subject,
    )


def _stc_hemi_image(stc, subject, hemi, clim, colormap):
    """Render one hemisphere via PyVista and return RGBA pixels."""
    brain = stc.plot(
        subject=f"sub-{subject}",
        subjects_dir=SUBJECTS_DIR,
        hemi=hemi,
        views="lat",
        surface="inflated",
        background="white",
        cortex="low_contrast",
        time_label=None,
        colormap=colormap,
        clim=clim,
        smoothing_steps=10,
        size=(800, 600),
        show_traces=False,
        time_viewer=False,
    )
    img = brain.screenshot(mode="rgba")
    brain.close()
    return img


def _two_hemi_brain_figure(stc, subject, clim, colormap, suptitle):
    fig, axes = plt.subplots(
        1, 2, figsize=figsize("full", aspect=0.45), constrained_layout=True
    )
    for ax, hemi in zip(axes, ["lh", "rh"]):
        ax.imshow(_stc_hemi_image(stc, subject, hemi, clim, colormap))
        ax.set_title(hemi)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(suptitle, fontsize=9)
    return fig


def _contrast_clim(abs_max):
    return dict(kind="value", pos_lims=[abs_max * 0.3, abs_max * 0.6, abs_max])


def _seq_clim(vmax):
    """Sequential colormap clim from 0 to `vmax` (with_adj r is non-negative on average)."""
    return dict(kind="value", lims=[0.0, vmax * 0.5, vmax])


def plot_brain_window(subject, data_window, vertices, clim, colormap, suptitle):
    stc = mne.SourceEstimate(
        data_window[:, None],
        vertices=vertices,
        tmin=0,
        tstep=1,
        subject=f"sub-{subject}",
    )
    return _two_hemi_brain_figure(stc, subject, clim, colormap, suptitle)


def _render_window_axes(
    axes_row,
    subject,
    data_t_x_s,
    vertices,
    mask,
    lo,
    hi,
    clim,
    colormap,
    hemis=("lh", "rh"),
):
    if not mask.any():
        for ax in axes_row:
            ax.set_title(f"[{lo}, {hi}] (no offsets)")
            ax.axis("off")
        return
    data_w = data_t_x_s[mask].mean(axis=0)
    stc = mne.SourceEstimate(
        data_w[:, None],
        vertices=vertices,
        tmin=0,
        tstep=1,
        subject=f"sub-{subject}",
    )
    for ax, hemi in zip(axes_row, hemis):
        try:
            ax.imshow(_stc_hemi_image(stc, subject, hemi, clim, colormap))
        except Exception as exc:
            ax.text(
                0.5,
                0.5,
                f"failed: {exc}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)


def plot_brain_all_windows(
    subject, data_t_x_s, vertices, clim, colormap, shifts_ms, suptitle
):
    n = len(WINDOWS_MS)
    fig, axes = plt.subplots(
        n,
        2,
        figsize=figsize("full", aspect=0.45 * n),
        constrained_layout=True,
    )
    if n == 1:
        axes = axes[None, :]
    for r, (lo, hi) in enumerate(WINDOWS_MS):
        mask = (shifts_ms >= lo) & (shifts_ms < hi)
        _render_window_axes(
            axes[r], subject, data_t_x_s, vertices, mask, lo, hi, clim, colormap
        )
        axes[r, 0].set_ylabel(f"[{lo}, {hi}] ms")
        if r == 0:
            for ax, hemi in zip(axes[r], ["lh", "rh"]):
                ax.set_title(hemi)
    fig.suptitle(suptitle, fontsize=9)
    return fig


def plot_brain_all_windows_all_subjects(
    per_subject_brain, suptitle, colormap, hemis=("lh", "rh")
):
    subjects = list(per_subject_brain.keys())
    n_rows = len(WINDOWS_MS)
    n_hemis = len(hemis)
    n_cols = n_hemis * len(subjects)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figsize("full", aspect=0.22 * n_rows),
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]
    for s_idx, subject in enumerate(subjects):
        entry = per_subject_brain[subject]
        data = entry["data"]
        vertices = entry["vertices"]
        shifts_ms = entry["shifts_ms"]
        clim = entry["clim"]
        for r, (lo, hi) in enumerate(WINDOWS_MS):
            mask = (shifts_ms >= lo) & (shifts_ms < hi)
            row_axes = axes[r, s_idx * n_hemis : (s_idx + 1) * n_hemis]
            _render_window_axes(
                row_axes,
                subject,
                data,
                vertices,
                mask,
                lo,
                hi,
                clim,
                colormap,
                hemis=hemis,
            )
            if r == 0:
                for ax, hemi in zip(row_axes, hemis):
                    label = (
                        f"sub-{subject}\n{hemi}" if n_hemis > 1 else f"sub-{subject}"
                    )
                    ax.set_title(label)
            if s_idx == 0:
                axes[r, 0].set_ylabel(f"[{lo}, {hi}] ms")
    fig.suptitle(suptitle, fontsize=9)
    return fig


def render_condition_brains(
    subject,
    condition_slug,
    data_t_x_s,
    vertices,
    shifts_ms,
    clim,
    colormap,
    suptitle_prefix,
    base,
):
    """Per-window + all-windows brain figures for a single condition. Skips silently if PyVista 3D is unavailable."""
    for lo, hi in WINDOWS_MS:
        mask = (shifts_ms >= lo) & (shifts_ms < hi)
        if not mask.any():
            print(f"  [warn] no offsets in window [{lo}, {hi}]")
            continue
        data_w = data_t_x_s[mask].mean(axis=0)
        try:
            fig = plot_brain_window(
                subject,
                data_w,
                vertices,
                clim,
                colormap,
                f"{suptitle_prefix}  [{lo}, {hi}] ms",
            )
            save_figure(
                fig, f"{base}_brain_window-{lo}-{hi}_{condition_slug}", PLOTS_DIR
            )
            plt.close(fig)
        except Exception as exc:
            print(
                f"  [warn] brain plot failed for window [{lo}, {hi}] ({condition_slug}): {exc}"
            )

    try:
        fig = plot_brain_all_windows(
            subject,
            data_t_x_s,
            vertices,
            clim,
            colormap,
            shifts_ms,
            suptitle=suptitle_prefix,
        )
        save_figure(fig, f"{base}_brain_all_windows_{condition_slug}", PLOTS_DIR)
        plt.close(fig)
    except Exception as exc:
        print(
            f"  [warn] all-windows brain plot failed for sub-{subject} ({condition_slug}): {exc}"
        )


def cluster_label_text():
    return f"cluster p < {CLUSTER_SIG_ALPHA}"


def plot_roi_curves(
    subject, stc_wadj, stc_arem, label_by_name, shifts_ms, mask_by_roi, label_text
):
    n = len(ROIS_LH)
    fig, axes = plt.subplots(
        n,
        1,
        figsize=figsize("full", aspect=0.4 * n),
        sharex=True,
        constrained_layout=True,
    )
    if n == 1:
        axes = [axes]

    for i, roi_name in enumerate(ROIS_LH):
        ax = axes[i]
        add_zero_line(ax)
        add_onset_line(ax)
        if roi_name not in label_by_name:
            ax.set_title(f"{ROI_SHORT_NAMES.get(roi_name, roi_name)} (missing)")
            ax.set_ylabel("Pearson r")
            ax.tick_params(labelbottom=True)
            continue
        shade_significance(
            ax,
            shifts_ms,
            mask_by_roi.get(roi_name),
            label_text=label_text if i == 0 else None,
        )
        label = label_by_name[roi_name]
        roi_wadj = stc_wadj.in_label(label).data.mean(axis=0)
        roi_arem = stc_arem.in_label(label).data.mean(axis=0)
        ax.plot(
            shifts_ms,
            roi_wadj,
            color=PALETTE["green"],
            label="adjective-present variant" if i == 0 else None,
        )
        ax.plot(
            shifts_ms,
            roi_arem,
            color=PALETTE["vermillion"],
            label="adjective-removed variant" if i == 0 else None,
        )
        ax.set_title(ROI_SHORT_NAMES.get(roi_name, roi_name))
        ax.set_ylabel("Pearson r")
        ax.tick_params(labelbottom=True)

    axes[-1].set_xlabel("Time relative to noun onset (ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
    )
    fig.suptitle(f"sub-{subject}", fontsize=9)
    return fig


def plot_roi_curves_all_subjects(per_subject_data, label_text):
    """6 (ROI) × 3 (subject) grid of with_adj / adj_removed ROI time courses.

    Rows are left-hemisphere language ROIs, columns are subjects. Aggregates the
    per-subject `plot_roi_curves` panels into a single figure; y-axis is shared
    within each row so subjects are comparable per ROI."""
    subjects = list(per_subject_data.keys())
    n_rows = len(ROIS_LH)
    n_cols = len(subjects)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figsize("full", aspect=0.32 * n_rows),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]

    legend_drawn = False
    for c, subject in enumerate(subjects):
        entry = per_subject_data[subject]
        shifts_ms = entry["shifts_ms"]
        roi_curves = entry["roi_curves"]
        mask_by_roi = entry["roi_masks"]
        for r, roi_name in enumerate(ROIS_LH):
            ax = axes[r, c]
            add_zero_line(ax)
            add_onset_line(ax)
            if r == 0:
                ax.set_title(f"sub-{subject}")
            if c == 0:
                ax.set_ylabel(f"{ROI_SHORT_NAMES.get(roi_name, roi_name)}\nPearson r")
            if roi_name not in roi_curves:
                continue
            first = not legend_drawn
            shade_significance(
                ax,
                shifts_ms,
                mask_by_roi.get(roi_name),
                label_text=label_text if first else None,
            )
            ax.plot(
                shifts_ms,
                roi_curves[roi_name]["with_adj"],
                color=PALETTE["green"],
                label="adjective-present variant" if first else None,
            )
            ax.plot(
                shifts_ms,
                roi_curves[roi_name]["adj_removed"],
                color=PALETTE["vermillion"],
                label="adjective-removed variant" if first else None,
            )
            ax.tick_params(labelbottom=True)
            if first:
                legend_drawn = True

    fig.supxlabel("Time relative to noun onset (ms)")
    by_label = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            by_label.setdefault(label, handle)
    fig.legend(
        list(by_label.values()),
        list(by_label.keys()),
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
    )
    return fig


def plot_cross_subject_contrast(per_subject_data):
    n = len(ROIS_LH)
    fig, axes = plt.subplots(
        n,
        1,
        figsize=figsize("full", aspect=0.4 * n),
        sharex=True,
        constrained_layout=True,
    )
    if n == 1:
        axes = [axes]

    for i, roi_name in enumerate(ROIS_LH):
        ax = axes[i]
        add_zero_line(ax)
        add_onset_line(ax)
        for subject, entry in per_subject_data.items():
            roi_data = entry["roi_contrast"]
            shifts_ms = entry["shifts_ms"]
            if roi_name not in roi_data:
                continue
            ax.plot(
                shifts_ms,
                roi_data[roi_name],
                color=SUBJECT_COLORS.get(subject, PALETTE["black"]),
                label=f"sub-{subject}" if i == 0 else None,
            )
        ax.set_title(ROI_SHORT_NAMES.get(roi_name, roi_name))
        ax.set_ylabel(r"$\Delta r$")
        ax.tick_params(labelbottom=True)

    axes[-1].set_xlabel("Time relative to noun onset (ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
    )
    return fig


def compute_masks_spatio_temporal(diff, adjacency, src_mask_by_roi, shifts_ms, base):
    print(
        f"  Running source-wide spatio-temporal cluster test ({CLUSTER_N_PERMUTATIONS} perms)..."
    )
    _tmap, clusters, p_vals, t_threshold = run_cluster_test(diff, adjacency)
    sig_idx = np.where(p_vals < CLUSTER_SIG_ALPHA)[0]
    print(
        f"  {len(clusters)} clusters, {len(sig_idx)} significant "
        f"(t_thr={t_threshold:.2f}, alpha={CLUSTER_SIG_ALPHA})"
    )
    n_offsets = len(shifts_ms)
    mask_by_roi = {}
    label_overlaps = {}
    for roi_name, src_mask in src_mask_by_roi.items():
        mask_by_roi[roi_name] = roi_temporal_mask(
            clusters, sig_idx, src_mask, n_offsets=n_offsets
        )
        overlaps = [bool(src_mask[np.unique(c[1])].any()) for c in clusters]
        label_overlaps[roi_name] = (overlaps, int(src_mask.sum()))
    write_cluster_report(
        PLOTS_DIR / f"{base}_clusters.txt",
        clusters,
        p_vals,
        shifts_ms,
        t_threshold,
        label_overlaps,
    )
    return mask_by_roi


def compute_masks_roi_temporal(diff, src_mask_by_roi, shifts_ms, base):
    print(
        f"  Running per-ROI temporal cluster tests ({CLUSTER_N_PERMUTATIONS} perms)..."
    )
    mask_by_roi = {}
    windows_by_roi = {}
    for roi_name, src_mask in src_mask_by_roi.items():
        mask, windows = roi_temporal_cluster_mask(diff, src_mask)
        mask_by_roi[roi_name] = mask
        windows_by_roi[roi_name] = windows
    n_sig = sum(
        any(p < CLUSTER_SIG_ALPHA for _, p in w) for w in windows_by_roi.values()
    )
    print(f"  {n_sig}/{len(windows_by_roi)} ROIs with a significant temporal cluster")
    write_roi_temporal_report(
        PLOTS_DIR / f"{base}_clusters.txt",
        windows_by_roi,
        shifts_ms,
        [
            "Per-ROI temporal cluster test (272-style, sources averaged within ROI)",
            f"Cluster-forming threshold: auto two-sided t at p < {CLUSTER_SIG_ALPHA}",
            f"Cluster-level alpha: {CLUSTER_SIG_ALPHA}",
            f"Permutations: {CLUSTER_N_PERMUTATIONS}",
        ],
    )
    return mask_by_roi


def compute_masks_roi_spatio_temporal(diff, adjacency, src_mask_by_roi, shifts_ms, base):
    print(
        f"  Running per-ROI spatio-temporal cluster tests ({CLUSTER_N_PERMUTATIONS} perms)..."
    )
    mask_by_roi = {}
    windows_by_roi = {}
    for roi_name, src_mask in src_mask_by_roi.items():
        mask, windows = roi_spatio_temporal_cluster_mask(diff, src_mask, adjacency)
        mask_by_roi[roi_name] = mask
        windows_by_roi[roi_name] = windows
    n_sig = sum(
        any(p < CLUSTER_SIG_ALPHA for _, p in w) for w in windows_by_roi.values()
    )
    print(
        f"  {n_sig}/{len(windows_by_roi)} ROIs with a significant spatio-temporal cluster"
    )
    write_roi_temporal_report(
        PLOTS_DIR / f"{base}_clusters.txt",
        windows_by_roi,
        shifts_ms,
        [
            "Per-ROI spatio-temporal cluster test (within-ROI sources × time)",
            f"Cluster-forming t-threshold: two-sided p < {CLUSTER_FORM_P} (hat sigma={HAT_SIGMA})",
            f"Cluster-level alpha: {CLUSTER_SIG_ALPHA}",
            f"Permutations: {CLUSTER_N_PERMUTATIONS}",
        ],
    )
    return mask_by_roi


def render_subject(subject, pooling):
    path = results_path(subject, pooling)
    if not path.exists():
        print(f"  [skip] no results pickle for sub-{subject} ({path.name})")
        return None

    with open(path, "rb") as f:
        payload = _CPUUnpickler(f).load()

    scores_source = payload["scores_source"]
    vertices = payload["vertices"]
    adjacency = payload["adjacency"]
    shifts_ms = np.asarray(payload["shifts_ms"])
    meg_sr = payload["meg_sr"]

    flat_wadj = _flatten_iter_folds(scores_source["with_adj"])
    flat_arem = _flatten_iter_folds(scores_source["adj_removed"])

    src_wadj = fold_mean_r(flat_wadj)
    src_arem = fold_mean_r(flat_arem)
    contrast = fold_mean_contrast(flat_wadj, flat_arem)

    contrast_clim = _contrast_clim(CONTRAST_CLIM_ABS)
    wadj_vmax = float(np.percentile(src_wadj, 99))
    wadj_clim = _seq_clim(wadj_vmax)
    base = name_base(subject, pooling)

    diff = paired_diff_z(flat_wadj, flat_arem)
    print(f"  diff shape: {diff.shape}  (iter*folds × offsets × sources)")

    try:
        labels = mne.read_labels_from_annot(
            f"sub-{subject}",
            parc="aparc.DKTatlas",
            subjects_dir=SUBJECTS_DIR,
            hemi="lh",
            verbose=False,
        )
        label_by_name = {lbl.name: lbl for lbl in labels}
    except Exception as exc:
        print(f"  [warn] cannot read DKTatlas for sub-{subject}: {exc}")
        label_by_name = {}

    missing = [n for n in ROIS_LH if n not in label_by_name]
    if missing:
        print(f"  [warn] DKT parcels missing for sub-{subject}: {missing}")

    src_mask_by_roi = {
        roi_name: roi_source_mask(label_by_name[roi_name], vertices)
        for roi_name in ROIS_LH
        if roi_name in label_by_name
    }

    if CLUSTER_METHOD == "spatio_temporal":
        mask_by_roi = compute_masks_spatio_temporal(
            diff, adjacency, src_mask_by_roi, shifts_ms, base
        )
    elif CLUSTER_METHOD == "roi_spatio_temporal":
        mask_by_roi = compute_masks_roi_spatio_temporal(
            diff, adjacency, src_mask_by_roi, shifts_ms, base
        )
    else:
        mask_by_roi = compute_masks_roi_temporal(diff, src_mask_by_roi, shifts_ms, base)

    render_condition_brains(
        subject,
        "contrast",
        contrast,
        vertices,
        shifts_ms,
        contrast_clim,
        CONTRAST_COLORMAP,
        suptitle_prefix=f"sub-{subject}  Δr",
        base=base,
    )
    render_condition_brains(
        subject,
        "with_adj",
        src_wadj,
        vertices,
        shifts_ms,
        wadj_clim,
        WITH_ADJ_COLORMAP,
        suptitle_prefix=f"sub-{subject}  r (with adj)",
        base=base,
    )
    if RENDER_ADJ_REMOVED_BRAIN:
        arem_clim = _seq_clim(float(np.percentile(src_arem, 99)))
        render_condition_brains(
            subject,
            "adj_removed",
            src_arem,
            vertices,
            shifts_ms,
            arem_clim,
            WITH_ADJ_COLORMAP,
            suptitle_prefix=f"sub-{subject}  r (adj removed)",
            base=base,
        )

    if not label_by_name:
        print(f"  [done] sub-{subject} (no DKT labels, ROI plots skipped)")
        return {
            "shifts_ms": shifts_ms,
            "roi_contrast": None,
        }

    tmin_s = float(shifts_ms[0]) / 1000.0
    tstep_s = 1.0 / meg_sr
    stc_wadj = make_stc(src_wadj, vertices, f"sub-{subject}", tmin_s, tstep_s)
    stc_arem = make_stc(src_arem, vertices, f"sub-{subject}", tmin_s, tstep_s)
    stc_contrast = make_stc(contrast, vertices, f"sub-{subject}", tmin_s, tstep_s)

    label_text = cluster_label_text()
    fig = plot_roi_curves(
        subject, stc_wadj, stc_arem, label_by_name, shifts_ms, mask_by_roi, label_text
    )
    save_figure(fig, f"{base}_roi_curves", PLOTS_DIR)
    plt.close(fig)

    roi_contrast = {}
    roi_curves = {}
    for roi_name in ROIS_LH:
        if roi_name in label_by_name:
            label = label_by_name[roi_name]
            roi_contrast[roi_name] = stc_contrast.in_label(label).data.mean(axis=0)
            roi_curves[roi_name] = {
                "with_adj": stc_wadj.in_label(label).data.mean(axis=0),
                "adj_removed": stc_arem.in_label(label).data.mean(axis=0),
            }

    print(f"  [done] sub-{subject}")
    return {
        "shifts_ms": shifts_ms,
        "roi_contrast": roi_contrast,
        "roi_curves": roi_curves,
        "roi_masks": mask_by_roi,
        "brain_contrast": {
            "data": contrast,
            "vertices": vertices,
            "clim": contrast_clim,
            "shifts_ms": shifts_ms,
        },
        "brain_with_adj": {
            "data": src_wadj,
            "vertices": vertices,
            "clim": wadj_clim,
            "shifts_ms": shifts_ms,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooling", type=int, default=DEFAULT_POOLING)
    args = parser.parse_args()
    pooling = args.pooling

    use_thesis_style()
    PLOTS_DIR.mkdir(exist_ok=True)

    per_subject_data = {}
    for subject in SUBJECTS:
        rendered = render_subject(subject, pooling)
        if rendered is None or rendered.get("roi_contrast") is None:
            continue
        per_subject_data[subject] = rendered

    if len(per_subject_data) >= 1:
        fig = plot_roi_curves_all_subjects(per_subject_data, cluster_label_text())
        save_figure(
            fig,
            f"273_adj_impact_source_native_{MODEL}_{pooling}_all_subjects_roi_curves",
            PLOTS_DIR,
        )
        plt.close(fig)
        print(
            f"  [done] aggregate ROI×subject curves ({len(per_subject_data)} subjects)"
        )

    if len(per_subject_data) >= 2:
        fig = plot_cross_subject_contrast(per_subject_data)
        save_figure(
            fig,
            f"273_adj_impact_source_native_{MODEL}_{pooling}_all_subjects_roi_contrast",
            PLOTS_DIR,
        )
        plt.close(fig)
        print(f"  [done] cross-subject overlay ({len(per_subject_data)} subjects)")

    if len(per_subject_data) >= 1:
        for condition_slug, suptitle, colormap, entry_key in [
            ("contrast", "Δr", CONTRAST_COLORMAP, "brain_contrast"),
            ("with_adj", "r (with adj)", WITH_ADJ_COLORMAP, "brain_with_adj"),
        ]:
            per_subject_brain = {
                s: entry[entry_key]
                for s, entry in per_subject_data.items()
                if entry_key in entry
            }
            if not per_subject_brain:
                continue
            for hemis, suffix in [
                (("lh", "rh"), f"brain_all_windows_{condition_slug}"),
                (("lh",), f"brain_all_windows_{condition_slug}_lh"),
                (("rh",), f"brain_all_windows_{condition_slug}_rh"),
            ]:
                try:
                    fig = plot_brain_all_windows_all_subjects(
                        per_subject_brain,
                        suptitle=suptitle,
                        colormap=colormap,
                        hemis=hemis,
                    )
                    save_figure(
                        fig,
                        f"273_adj_impact_source_native_{MODEL}_{pooling}_all_subjects_{suffix}",
                        PLOTS_DIR,
                    )
                    plt.close(fig)
                    print(
                        f"  [done] cross-subject {suffix} ({len(per_subject_brain)} subjects)"
                    )
                except Exception as exc:
                    print(f"  [warn] cross-subject {suffix} failed: {exc}")

    print(f"Wrote figures to {PLOTS_DIR}")
