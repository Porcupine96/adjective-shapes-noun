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

MEG_SR = 60
LFREQ = 0.5
N_SMOOTH = 2
N_PCA_COMPONENTS = 50
N_SPLITS = 5
(WINDOW_LEFT_MS, WINDOW_RIGHT_MS) = (-2000, 2000)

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


def get_dataset(data, session_meg_data, offset):
    X, sensor = [], []
    for d in data:
        meg_data = session_meg_data[d["session"]]
        meg = get_meg_data_at_offset(d["meg_onset"], meg_data, offset)

        if meg is not None:
            X.append(d["ctx_word_embedding"])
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


def per_target_corr(y_true, y_pred):
    """Vectorized per-target Pearson r over (n_samples, n_targets) arrays."""
    yt = y_true - y_true.mean(axis=0, keepdims=True)
    yp = y_pred - y_pred.mean(axis=0, keepdims=True)
    num = (yt * yp).sum(axis=0)
    den = np.sqrt((yt ** 2).sum(axis=0) * (yp ** 2).sum(axis=0))
    return num / den


def train_and_evaluate(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    alphas = []
    fold_corr = []

    for train_idx, test_idx in kf.split(y):
        scaler = StandardScaler()
        y_scaler = StandardScaler()
        pca = PCA(n_components=N_PCA_COMPONENTS)

        X_train = pca.fit_transform(scaler.fit_transform(X[train_idx]))
        y_train_scaled = y_scaler.fit_transform(y[train_idx])

        if FIX_ALPHA:
            model = Ridge(alpha=ALPHA, solver="svd")
        else:
            model = RidgeCV(alphas=ALPHAS, cv=CV, solver="svd", solver_params=SOLVER_PARAMS)
        model.fit(X_train, y_train_scaled)

        if not FIX_ALPHA:
            alphas.append(model.best_alphas_)

        y_test = y[test_idx]

        X_test = pca.transform(scaler.transform(X[test_idx]))
        pred = y_scaler.inverse_transform(model.predict(X_test))
        fold_corr.append(per_target_corr(y_test, pred))

    return np.stack(fold_corr), alphas


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--pooling", type=int, default=DEFAULT_POOLING)
    args = parser.parse_args()

    POOLING = args.pooling
    SUBJECT = f"{args.subject:03d}"
    DATA_PATH = Path(__file__).parent / f"repro_dataset_{MODEL}_{POOLING}_sub-{SUBJECT}.pkl"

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
        pick_ori="max-power",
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
    print(f"Total trials: {len(data)}")

    window = np.arange(
        math.floor(WINDOW_LEFT_MS / 1000 * MEG_SR),
        math.ceil(WINDOW_RIGHT_MS / 1000 * MEG_SR) + 1,
    )

    scores_per_offset = []
    alphas_per_offset = []

    for offset in tqdm(window):
        X, X_sensor = get_dataset(data, session_meg_data, offset=offset)
        y_source = project_sensor_to_source(X_sensor, sensor_info, beam)
        c, alphas = train_and_evaluate(X, y_source)
        scores_per_offset.append(c)
        alphas_per_offset.append(alphas)

    scores_source = np.stack(scores_per_offset, axis=1)
    print(f"scores_source shape: {scores_source.shape}")

    print("Computing source-space adjacency...")
    adjacency = spatial_src_adjacency(fwd["src"], verbose=False)
    shifts_ms = window * 1000 / MEG_SR

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"271b_all_words_source_native_{MODEL}_{POOLING}_sub-{SUBJECT}.pkl"

    payload = {
        "model": MODEL,
        "pooling": POOLING,
        "subject": SUBJECT,
        "window_ms": (WINDOW_LEFT_MS, WINDOW_RIGHT_MS),
        "meg_sr": MEG_SR,
        "lfreq": LFREQ,
        "shifts_ms": shifts_ms,
        "scores_source": scores_source,
        "alphas": alphas_per_offset,
        "ch_names": ch_names,
        "vertices": fsave_vertices,
        "adjacency": adjacency,
        "lcmv_reg": LCMV_REG,
        "fix_alpha": FIX_ALPHA,
        "alphas_grid": ALPHAS,
        "n_splits": N_SPLITS,
        "n_pca_components": N_PCA_COMPONENTS,
    }

    with open(out_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Saved results to {out_path}")
