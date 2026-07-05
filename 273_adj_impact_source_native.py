import argparse
import math
import pickle
import mne
import numpy as np

from himalaya.ridge import Ridge, RidgeCV
from mne import spatial_src_adjacency
from mne.beamformer import apply_lcmv_epochs, make_lcmv
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from tqdm import tqdm

from load_session_data import config, load_session_data
from model_utils import setup_backend


MODEL = "gpt2-xl"
DEFAULT_POOLING = 24
DEFAULT_PICK_ORI = "max-power"
PICK_ORI_CHOICES = ["max-power", "normal", "vector", "none"]

MEG_SR = 60
LFREQ = 0.5
N_SMOOTH = 2
N_PCA_COMPONENTS = 50
N_SPLITS = 30
N_ITERATIONS = 10
SAMPLING_SEED = 42
(WINDOW_LEFT_MS, WINDOW_RIGHT_MS) = (-100, 1000)

FIX_ALPHA = True
CV = 5
ALPHAS = np.logspace(-1, 6, 20)
SOLVER_PARAMS = {"n_targets_batch": 10, "n_alphas_batch": 1}
ALPHA = 78475.98

LCMV_REG = 0.05

SHERLOCK_PREPROC_DIR = Path("/projects/semaccess/data/sherlock/derivatives/preprocessed")
SHERLOCK_HP_DIR = SHERLOCK_PREPROC_DIR / f"sr-{MEG_SR}" / f"hp-{LFREQ}"


def get_meg_data_at_offset(meg_onset, meg_data, offset):
    idx = meg_onset + offset

    check_start = meg_onset + math.floor(WINDOW_LEFT_MS / 1000 * MEG_SR) - N_SMOOTH
    check_end = meg_onset + math.ceil(WINDOW_RIGHT_MS / 1000 * MEG_SR) + N_SMOOTH + 1

    if check_start < 0 or check_end > len(meg_data) or np.isnan(meg_data[check_start:check_end]).any():
        return None

    start_idx = idx - N_SMOOTH
    end_idx = idx + N_SMOOTH + 1

    return np.mean(meg_data[start_idx:end_idx], axis=0)


def get_with_adj_dataset(data, session_meg_data, offset):
    X_with_adj, X_adj_removed, sensor = [], [], []
    for d in data:
        meg_data = session_meg_data[d["session"]]
        meg = get_meg_data_at_offset(d["meg_onset"], meg_data, offset)

        if meg is not None:
            X_with_adj.append(d["ctx_noun_embedding"])
            X_adj_removed.append(d["ctx_noun_no_adj_embedding"])
            sensor.append(meg)

    return (
        np.array(X_with_adj, dtype=np.float32),
        np.array(X_adj_removed, dtype=np.float32),
        np.array(sensor, dtype=np.float32),
    )


def get_no_adj_dataset(data, session_meg_data, offset):
    X, sensor = [], []
    for d in data:
        meg_data = session_meg_data[d["session"]]
        meg = get_meg_data_at_offset(d["meg_onset"], meg_data, offset)

        if meg is not None:
            X.append(d["ctx_noun_embedding"])
            sensor.append(meg)

    return (
        np.array(X, dtype=np.float32),
        np.array(sensor, dtype=np.float32),
    )


def project_sensor_to_source(X_sensor, sensor_info, beam):
    fake = X_sensor.T[None, :, :]  # (1, n_channels, n_trials)
    epochs = mne.EpochsArray(fake, sensor_info, tmin=0, verbose=False)
    stcs = list(apply_lcmv_epochs(epochs, beam))
    return stcs[0].data.T.astype(np.float32)  # (n_trials, n_sources)


def _to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def per_target_corr(y_true, y_pred):
    """Vectorized per-target Pearson r over (n_samples, n_targets) arrays."""
    yt = y_true - y_true.mean(axis=0, keepdims=True)
    yp = y_pred - y_pred.mean(axis=0, keepdims=True)
    num = (yt * yp).sum(axis=0)
    den = np.sqrt((yt ** 2).sum(axis=0) * (yp ** 2).sum(axis=0))
    return num / den


def train_and_evaluate(X_with_adj, X_adj_removed, y_with_adj, X_no_adj, y_no_adj):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    fold_corr_with_adj = []
    fold_corr_adj_removed = []
    fold_corr_without_adj = []

    for (train_adj_idx, test_adj_idx), (train_noadj_idx, test_noadj_idx) in zip(
        kf.split(y_with_adj), kf.split(y_no_adj)
    ):
        scaler = StandardScaler()
        y_scaler = StandardScaler()
        pca = PCA(n_components=N_PCA_COMPONENTS)

        X_train_raw = np.concatenate(
            [X_no_adj[train_noadj_idx], X_with_adj[train_adj_idx]]
        )
        y_train_raw = np.concatenate(
            [y_no_adj[train_noadj_idx], y_with_adj[train_adj_idx]]
        )

        X_train = pca.fit_transform(scaler.fit_transform(X_train_raw))
        y_train_scaled = y_scaler.fit_transform(y_train_raw)

        if FIX_ALPHA:
            model = Ridge(alpha=ALPHA, solver="svd")
        else:
            model = RidgeCV(alphas=ALPHAS, cv=CV, solver="svd", solver_params=SOLVER_PARAMS)
        model.fit(X_train, y_train_scaled)

        y_test_with_adj = y_with_adj[test_adj_idx]

        X_test_wadj = pca.transform(scaler.transform(X_with_adj[test_adj_idx]))
        pred_wadj = _to_numpy(y_scaler.inverse_transform(_to_numpy(model.predict(X_test_wadj))))
        fold_corr_with_adj.append(per_target_corr(y_test_with_adj, pred_wadj))

        X_test_arem = pca.transform(scaler.transform(X_adj_removed[test_adj_idx]))
        pred_arem = _to_numpy(y_scaler.inverse_transform(_to_numpy(model.predict(X_test_arem))))
        fold_corr_adj_removed.append(per_target_corr(y_test_with_adj, pred_arem))

        y_test_no_adj = y_no_adj[test_noadj_idx]
        X_test_woadj = pca.transform(scaler.transform(X_no_adj[test_noadj_idx]))
        pred_woadj = _to_numpy(y_scaler.inverse_transform(_to_numpy(model.predict(X_test_woadj))))
        fold_corr_without_adj.append(per_target_corr(y_test_no_adj, pred_woadj))

    return (
        np.stack(fold_corr_with_adj),
        np.stack(fold_corr_adj_removed),
        np.stack(fold_corr_without_adj),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--pooling", type=int, default=DEFAULT_POOLING)
    parser.add_argument("--pick-ori", choices=PICK_ORI_CHOICES, default=DEFAULT_PICK_ORI)
    args = parser.parse_args()

    SUBJECT = f"{args.subject:03d}"
    POOLING = args.pooling
    PICK_ORI = None if args.pick_ori == "none" else args.pick_ori
    DATA_PATH = Path(__file__).parent / f"noun_dataset_fixed_{MODEL}_{POOLING}_sub-{SUBJECT}.pkl"

    raw_info_path = SHERLOCK_HP_DIR / f"sub-{SUBJECT}_ses-001_filtered_clean-raw.fif"
    fwd_path = SHERLOCK_PREPROC_DIR / f"sub-{SUBJECT}-meg-surface-fwd.fif"
    cov_path = SHERLOCK_HP_DIR / f"sub-{SUBJECT}_cov.fif"
    for label, path in [("raw", raw_info_path), ("fwd", fwd_path), ("cov", cov_path)]:
        assert path.exists(), f"Missing {label} for sub-{SUBJECT}: {path}"

    config.preproc_dir = SHERLOCK_HP_DIR.parent

    backend, _ = setup_backend()

    session_meg_data = {}
    for i in range(1, 11):
        params = {
            "sessions": [i],
            "bids_subject": SUBJECT,
            "meg_sr": MEG_SR,
            "lfreq": LFREQ,
            "channels": None,
            "use_cache": False,
        }
        meg_data, ch_names, _, _ = load_session_data(params)
        session_meg_data[i] = meg_data

    print(f"Loaded {len(ch_names)} MEG channels per session")

    print("Building LCMV beamformer...")
    raw_for_info = mne.io.read_raw_fif(raw_info_path, verbose=False)
    raw_for_info.pick(ch_names)
    fwd = mne.read_forward_solution(fwd_path, verbose=False)
    cov = mne.read_cov(cov_path, verbose=False)
    beam = make_lcmv(
        raw_for_info.info,
        fwd,
        cov,
        reg=LCMV_REG,
        pick_ori=PICK_ORI,
        weight_norm="unit-noise-gain",
    )
    sensor_info = mne.create_info(
        ch_names=ch_names,
        sfreq=MEG_SR,
        ch_types=raw_for_info.info.get_channel_types(),
    )
    fsave_vertices = [fwd["src"][0]["vertno"], fwd["src"][1]["vertno"]]
    n_sources = sum(len(v) for v in fsave_vertices)
    print(f"LCMV beamformer ready ({n_sources} sources)")

    with open(DATA_PATH, "rb") as f:
        data = pickle.load(f)

    with_adj_data = [d for d in data if d["has_adj"]]
    no_adj_data = [d for d in data if not d["has_adj"]]
    n_sample = len(with_adj_data)

    print(f"Total data points: {len(data)} (with_adj={len(with_adj_data)}, no_adj={len(no_adj_data)})")
    print(f"Sampling {n_sample} from no_adj per iteration ({N_ITERATIONS} iterations)")

    rng = np.random.default_rng(SAMPLING_SEED)
    sampled_no_adj_per_iter = [
        [no_adj_data[i] for i in rng.choice(len(no_adj_data), size=n_sample, replace=False)]
        for _ in range(N_ITERATIONS)
    ]

    window = np.arange(
        math.floor(WINDOW_LEFT_MS / 1000 * MEG_SR),
        math.ceil(WINDOW_RIGHT_MS / 1000 * MEG_SR) + 1,
    )

    scores_with_adj_iter = []
    scores_adj_removed_iter = []
    scores_without_adj_iter = []

    for iteration in range(N_ITERATIONS):
        no_adj_sampled = sampled_no_adj_per_iter[iteration]

        scores_with_adj_offsets = []
        scores_adj_removed_offsets = []
        scores_without_adj_offsets = []

        for offset in tqdm(window, desc=f"Iter {iteration + 1}/{N_ITERATIONS}"):
            X_with_adj, X_adj_removed, sensor_with_adj = get_with_adj_dataset(
                with_adj_data, session_meg_data, offset=offset
            )
            X_no_adj, sensor_no_adj = get_no_adj_dataset(
                no_adj_sampled, session_meg_data, offset=offset
            )

            n_wadj = sensor_with_adj.shape[0]
            sensor_union = np.concatenate([sensor_with_adj, sensor_no_adj], axis=0)
            y_source_union = project_sensor_to_source(sensor_union, sensor_info, beam)
            y_source_with_adj = y_source_union[:n_wadj]
            y_source_no_adj = y_source_union[n_wadj:]

            c_wadj, c_arem, c_woadj = train_and_evaluate(
                X_with_adj=X_with_adj,
                X_adj_removed=X_adj_removed,
                y_with_adj=y_source_with_adj,
                X_no_adj=X_no_adj,
                y_no_adj=y_source_no_adj,
            )

            scores_with_adj_offsets.append(c_wadj)
            scores_adj_removed_offsets.append(c_arem)
            scores_without_adj_offsets.append(c_woadj)

        scores_with_adj_iter.append(np.stack(scores_with_adj_offsets))
        scores_adj_removed_iter.append(np.stack(scores_adj_removed_offsets))
        scores_without_adj_iter.append(np.stack(scores_without_adj_offsets))

    # Stack to (n_iterations, n_offsets, n_folds, n_sources)
    scores_with_adj_source = np.stack(scores_with_adj_iter)
    scores_adj_removed_source = np.stack(scores_adj_removed_iter)
    scores_without_adj_source = np.stack(scores_without_adj_iter)
    print(f"scores_source shape: {scores_with_adj_source.shape}")

    print("Computing source-space adjacency...")
    adjacency = spatial_src_adjacency(fwd["src"], verbose=False)
    shifts_ms = window * 1000 / MEG_SR

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"273_adj_impact_source_native_{MODEL}_{POOLING}_sub-{SUBJECT}.pkl"

    payload = {
        "model": MODEL,
        "pooling": POOLING,
        "subject": SUBJECT,
        "window_ms": (WINDOW_LEFT_MS, WINDOW_RIGHT_MS),
        "meg_sr": MEG_SR,
        "lfreq": LFREQ,
        "shifts_ms": shifts_ms,
        "scores_source": {
            "with_adj": scores_with_adj_source,
            "adj_removed": scores_adj_removed_source,
            "without_adj": scores_without_adj_source,
        },
        "ch_names": ch_names,
        "vertices": fsave_vertices,
        "adjacency": adjacency,
        "lcmv_reg": LCMV_REG,
        "pick_ori": PICK_ORI,
        "fix_alpha": FIX_ALPHA,
        "alphas_grid": ALPHAS,
        "n_splits": N_SPLITS,
        "n_iterations": N_ITERATIONS,
        "n_pca_components": N_PCA_COMPONENTS,
        "n_with_adj": len(with_adj_data),
        "n_no_adj": len(no_adj_data),
    }

    with open(out_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Saved results to {out_path}")
