"""Plot the source-native all-words encoding analysis.

Reads pickles produced by `271b_all_words_source_native.py` (where ridge was
trained on per-source MEG, so values are real Pearson r per source) and
renders, per subject:
- Brain maps of the source-space r in each post-onset window.
- ROI time courses for left-hemisphere language parcels (DKT atlas).

If 2+ subjects have results, also produces a cross-subject ROI overlay.

No sensor topomaps here — this pipeline never computes per-channel scores.

Requires a local copy of the FreeSurfer/fastsurfer `subjects_dir` (rsync
`fastsurfer/sub-{S}/{label,surf}` from the cluster).
"""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

from plot_utils import (
    PALETTE,
    add_onset_line,
    add_zero_line,
    figsize,
    save_figure,
    use_thesis_style,
)

try:
    mne.viz.set_3d_backend("pyvistaqt")
    mne.viz.set_3d_options(antialias=True)
    _HAS_3D = True
except Exception as _exc:
    print(f"[warn] PyVista 3D backend unavailable ({_exc}); brain plots will be skipped.")
    _HAS_3D = False

SUBJECTS = ["001", "002", "003"]
MODEL = "gpt2-xl"
DEFAULT_POOLING = 24
POOLING = DEFAULT_POOLING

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

HEMI_LABELS = {"lh": "Left hemisphere", "rh": "Right hemisphere"}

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

ROI_LAYOUTS = {
    "1x6": (6, 1),
    "2x3": (2, 3),
    "3x2": (3, 2),
}
DEFAULT_ROI_LAYOUT = "3x2"
ROI_LAYOUT = DEFAULT_ROI_LAYOUT

RESULTS_DIR = Path(__file__).parent / "results"
PLOTS_DIR = Path(__file__).parent / "plots"
SUBJECTS_DIR = Path(__file__).parent / "fastsurfer"

SUBJECT_COLORS = {
    "001": PALETTE["blue"],
    "002": PALETTE["orange"],
    "003": PALETTE["green"],
}


def results_path(subject):
    return RESULTS_DIR / f"271b_all_words_source_native_{MODEL}_{POOLING}_sub-{subject}.pkl"


def name_base(subject):
    return f"271b_all_words_source_native_{MODEL}_{POOLING}_sub-{subject}"


def fold_mean_r(scores):
    """Average per-fold correlations using Fisher r-to-z. scores: (folds, ...)."""
    return np.tanh(np.arctanh(scores).mean(axis=0))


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
    )
    img = brain.screenshot(mode="rgba")
    brain.close()
    return img


def _two_hemi_brain_figure(stc, subject, clim, colormap, suptitle):
    fig, axes = plt.subplots(1, 2, figsize=figsize("full", aspect=0.45), constrained_layout=True)
    for ax, hemi in zip(axes, ["lh", "rh"]):
        ax.imshow(_stc_hemi_image(stc, subject, hemi, clim, colormap))
        ax.set_title(hemi)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(suptitle, fontsize=9)
    return fig


def _r_clim(abs_max):
    return dict(kind="value", lims=[0, abs_max * 0.6, abs_max])


def plot_brain_window(subject, r_window, vertices, abs_max, lo_ms, hi_ms):
    stc = mne.SourceEstimate(
        r_window[:, None],
        vertices=vertices,
        tmin=0,
        tstep=1,
        subject=f"sub-{subject}",
    )
    return _two_hemi_brain_figure(
        stc, subject, _r_clim(abs_max), "Reds",
        f"sub-{subject}  r  [{lo_ms}, {hi_ms}] ms",
    )


def _render_window_axes(axes_row, subject, data_t_x_s, vertices, mask, lo, hi, clim, colormap, hemis=("lh", "rh")):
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
            ax.text(0.5, 0.5, f"failed: {exc}", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)


def plot_brain_all_windows(subject, data_t_x_s, vertices, abs_max, shifts_ms, suptitle):
    hemis = ("lh", "rh")
    n_per_col = (len(WINDOWS_MS) + 1) // 2
    col_groups = [WINDOWS_MS[:n_per_col], WINDOWS_MS[n_per_col:]]
    clim = _r_clim(abs_max)
    fig = plt.figure(figsize=figsize("full", aspect=0.2 * n_per_col))
    subfigs = np.atleast_1d(fig.subfigures(1, len(col_groups), wspace=0.05))
    for group, subfig in zip(col_groups, subfigs):
        lo_g, hi_g = group[0][0], group[-1][1]
        subfig.suptitle(f"[{lo_g}, {hi_g}] ms", fontsize=9)
        axes = np.asarray(subfig.subplots(len(group), len(hemis))).reshape(len(group), len(hemis))
        for r, (lo, hi) in enumerate(group):
            mask = (shifts_ms >= lo) & (shifts_ms < hi)
            _render_window_axes(axes[r], subject, data_t_x_s, vertices, mask, lo, hi, clim, "Reds", hemis=hemis)
            axes[r, 0].set_ylabel(f"[{lo}, {hi}] ms")
            if r == 0:
                for ax, hemi in zip(axes[r], hemis):
                    ax.set_title(HEMI_LABELS[hemi])
    fig.suptitle(suptitle, fontsize=10)
    return fig


def plot_brain_all_windows_all_subjects(per_subject_brain, suptitle, hemis=("lh", "rh")):
    subjects = list(per_subject_brain.keys())
    n_rows = len(WINDOWS_MS)
    n_hemis = len(hemis)
    n_cols = n_hemis * len(subjects)
    fig, axes = plt.subplots(
        n_rows, n_cols,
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
        clim = _r_clim(entry["abs_max"])
        for r, (lo, hi) in enumerate(WINDOWS_MS):
            mask = (shifts_ms >= lo) & (shifts_ms < hi)
            row_axes = axes[r, s_idx * n_hemis:(s_idx + 1) * n_hemis]
            _render_window_axes(row_axes, subject, data, vertices, mask, lo, hi, clim, "Reds", hemis=hemis)
            if r == 0:
                for ax, hemi in zip(row_axes, hemis):
                    label = f"sub-{subject}\n{hemi}" if n_hemis > 1 else f"sub-{subject}"
                    ax.set_title(label)
            if s_idx == 0:
                axes[r, 0].set_ylabel(f"[{lo}, {hi}] ms")
    fig.suptitle(suptitle, fontsize=9)
    return fig


def _make_roi_grid():
    """Create the ROI subplot grid for the active ROI_LAYOUT.

    Returns the figure, a flat array of axes, and the (rows, cols) used.
    """
    n_rows, n_cols = ROI_LAYOUTS[ROI_LAYOUT]
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figsize("full", aspect=0.4 * n_rows),
        sharex=True,
        constrained_layout=True,
    )
    return fig, np.atleast_1d(axes).ravel(), n_rows, n_cols


def _bottom_row_axes(axes, n_rows, n_cols, n_used):
    """The bottom-most used axis in each column — these carry the x-axis label."""
    bottom = []
    for col in range(n_cols):
        for row in range(n_rows - 1, -1, -1):
            idx = row * n_cols + col
            if idx < n_used:
                bottom.append(axes[idx])
                break
    return bottom


def plot_roi_curves(subject, stc_r, label_by_name, shifts_ms):
    fig, axes, n_rows, n_cols = _make_roi_grid()

    color = SUBJECT_COLORS.get(subject, PALETTE["blue"])
    for i, roi_name in enumerate(ROIS_LH):
        ax = axes[i]
        add_zero_line(ax)
        add_onset_line(ax)
        if roi_name not in label_by_name:
            ax.set_title(f"{ROI_SHORT_NAMES.get(roi_name, roi_name)} (missing)")
            ax.set_ylabel("Pearson r")
            ax.tick_params(labelbottom=True)
            continue
        label = label_by_name[roi_name]
        roi_r = stc_r.in_label(label).data.mean(axis=0)
        ax.plot(shifts_ms, roi_r, color=color)
        ax.set_title(ROI_SHORT_NAMES.get(roi_name, roi_name))
        ax.set_ylabel("Pearson r")
        ax.tick_params(labelbottom=True)

    for ax in axes[len(ROIS_LH):]:
        ax.axis("off")
    for ax in _bottom_row_axes(axes, n_rows, n_cols, len(ROIS_LH)):
        ax.set_xlabel("Time relative to word onset (ms)")
    fig.suptitle(f"sub-{subject}", fontsize=9)
    return fig


def plot_cross_subject_roi(per_subject_data):
    fig, axes, n_rows, n_cols = _make_roi_grid()

    for i, roi_name in enumerate(ROIS_LH):
        ax = axes[i]
        add_zero_line(ax)
        add_onset_line(ax)
        for subject, entry in per_subject_data.items():
            roi_data = entry["roi_r"]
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
        ax.set_ylabel("Pearson r")
        ax.tick_params(labelbottom=True)

    for ax in axes[len(ROIS_LH):]:
        ax.axis("off")
    for ax in _bottom_row_axes(axes, n_rows, n_cols, len(ROIS_LH)):
        ax.set_xlabel("Time relative to word onset (ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
    )
    return fig


def render_subject(subject):
    path = results_path(subject)
    if not path.exists():
        print(f"  [skip] no results pickle for sub-{subject} ({path.name})")
        return None

    with open(path, "rb") as f:
        payload = pickle.load(f)

    scores_source = payload["scores_source"]
    vertices = payload["vertices"]
    shifts_ms = np.asarray(payload["shifts_ms"])
    meg_sr = payload["meg_sr"]

    src_r = fold_mean_r(scores_source)
    abs_max_source = float(np.percentile(src_r, 99))
    base = name_base(subject)

    for lo, hi in WINDOWS_MS:
        if not _HAS_3D:
            break
        mask = (shifts_ms >= lo) & (shifts_ms < hi)
        if not mask.any():
            print(f"  [warn] no offsets in window [{lo}, {hi}]")
            continue
        r_w = src_r[mask].mean(axis=0)
        try:
            fig = plot_brain_window(subject, r_w, vertices, abs_max_source, lo, hi)
            save_figure(fig, f"{base}_brain_window-{lo}-{hi}", PLOTS_DIR)
            plt.close(fig)
        except Exception as exc:
            print(f"  [warn] brain plot failed for window [{lo}, {hi}]: {exc}")

    if _HAS_3D:
        try:
            fig = plot_brain_all_windows(
                subject, src_r, vertices, abs_max_source, shifts_ms,
                suptitle=f"Subject {subject}",
            )
            save_figure(fig, f"{base}_brain_all_windows", PLOTS_DIR)
            plt.close(fig)
        except Exception as exc:
            print(f"  [warn] all-windows brain plot failed for sub-{subject}: {exc}")

    try:
        labels = mne.read_labels_from_annot(
            f"sub-{subject}",
            parc="aparc.DKTatlas",
            subjects_dir=SUBJECTS_DIR,
            hemi="lh",
            verbose=False,
        )
    except Exception as exc:
        print(f"  [warn] cannot read DKTatlas for sub-{subject}: {exc}")
        return {"shifts_ms": shifts_ms, "roi_r": None}

    label_by_name = {lbl.name: lbl for lbl in labels}
    missing = [n for n in ROIS_LH if n not in label_by_name]
    if missing:
        print(f"  [warn] DKT parcels missing for sub-{subject}: {missing}")
        print(f"         available LH labels: {sorted(label_by_name.keys())}")

    tmin_s = float(shifts_ms[0]) / 1000.0
    tstep_s = 1.0 / meg_sr
    stc_r = make_stc(src_r, vertices, f"sub-{subject}", tmin_s, tstep_s)

    fig = plot_roi_curves(subject, stc_r, label_by_name, shifts_ms)
    save_figure(fig, f"{base}_roi_curves", PLOTS_DIR)
    plt.close(fig)

    roi_r = {}
    for roi_name in ROIS_LH:
        if roi_name in label_by_name:
            label = label_by_name[roi_name]
            roi_r[roi_name] = stc_r.in_label(label).data.mean(axis=0)

    print(f"  [done] sub-{subject}")
    return {
        "shifts_ms": shifts_ms,
        "roi_r": roi_r,
        "brain": {
            "data": src_r,
            "vertices": vertices,
            "abs_max": abs_max_source,
            "shifts_ms": shifts_ms,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooling", type=int, default=DEFAULT_POOLING)
    parser.add_argument(
        "--roi-layout",
        choices=sorted(ROI_LAYOUTS),
        default=DEFAULT_ROI_LAYOUT,
        help="Grid layout for the ROI time-course plots (default: 3x2).",
    )
    args = parser.parse_args()
    POOLING = args.pooling
    ROI_LAYOUT = args.roi_layout

    use_thesis_style()
    PLOTS_DIR.mkdir(exist_ok=True)

    per_subject_data = {}
    for subject in SUBJECTS:
        rendered = render_subject(subject)
        if rendered is None or rendered["roi_r"] is None:
            continue
        per_subject_data[subject] = rendered

    if len(per_subject_data) >= 2:
        fig = plot_cross_subject_roi(per_subject_data)
        save_figure(
            fig,
            f"271b_all_words_source_native_{MODEL}_{POOLING}_all_subjects_roi",
            PLOTS_DIR,
        )
        plt.close(fig)
        print(f"  [done] cross-subject overlay ({len(per_subject_data)} subjects)")

    if _HAS_3D and len(per_subject_data) >= 1:
        per_subject_brain = {
            s: entry["brain"] for s, entry in per_subject_data.items() if "brain" in entry
        }
        if per_subject_brain:
            for hemis, suffix in [
                (("lh", "rh"), "brain_all_windows"),
                (("lh",), "brain_all_windows_lh"),
                (("rh",), "brain_all_windows_rh"),
            ]:
                try:
                    fig = plot_brain_all_windows_all_subjects(
                        per_subject_brain, suptitle="r", hemis=hemis,
                    )
                    save_figure(
                        fig,
                        f"271b_all_words_source_native_{MODEL}_{POOLING}_all_subjects_{suffix}",
                        PLOTS_DIR,
                    )
                    plt.close(fig)
                    print(
                        f"  [done] cross-subject {suffix} ({len(per_subject_brain)} subjects)"
                    )
                except Exception as exc:
                    print(f"  [warn] cross-subject {suffix} failed: {exc}")

    print(f"Wrote figures to {PLOTS_DIR}")
