import pickle
import math
import argparse
import numpy as np
from pathlib import Path
from load_session_data import load_session_data
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from himalaya.ridge import RidgeCV, Ridge
from model_utils import setup_backend
from tqdm import tqdm

MODEL = "gpt2-xl"
DEFAULT_POOLING = 24

MEG_SR = 60
N_SMOOTH = 2
N_PCA_COMPONENTS = 50
N_SPLITS = 10
(WINDOW_LEFT_MS, WINDOW_RIGHT_MS) = (-2000, 2000)


FIX_ALPHA = True

CV = 5
ALPHAS = np.logspace(3, 12, 20)
SOLVER_PARAMS = {"n_targets_batch": 100, "n_alphas_batch": 5}

ALPHA = 78475.98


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
    ctx_word_X = []
    y = []

    for d in data:
        meg_data = session_meg_data[d["session"]]
        meg = get_meg_data_at_offset(d["meg_onset"], meg_data, offset)

        if meg is not None:
            ctx_word_X.append(d["ctx_word_embedding"])
            y.append(meg)

    return (
        np.array(ctx_word_X, dtype=np.float32),
        np.array(y, dtype=np.float32),
    )


def train_and_evaluate(X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    alphas, correlations = [], []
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

        # eval
        X_test = pca.transform(scaler.transform(X[test_idx]))

        pred_scaled = model.predict(X_test)
        pred = y_scaler.inverse_transform(pred_scaled)

        y_test = y[test_idx]
        for ch in range(y_test.shape[1]):
            corr = np.corrcoef(y_test[:, ch], pred[:, ch])[0, 1]
            correlations.append(corr)

    mean_corr = np.mean(correlations)
    return mean_corr, alphas


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--pooling", type=int, default=DEFAULT_POOLING)
    args = parser.parse_args()

    POOLING = args.pooling
    SUBJECT = f"{args.subject:03d}"
    DATA_PATH = Path(__file__).parent / f"repro_dataset_{MODEL}_{POOLING}_sub-{SUBJECT}.pkl"

    backend, _ = setup_backend()

    session_meg_data = {}
    for i in range(1, 11):
        params = {
            "sessions": [i],
            "bids_subject": SUBJECT,
            "meg_sr": MEG_SR,
            "lfreq": 0.5,
            "channels": "^MLT.*",
            "use_cache": False
        }

        data, ch_names, events, deprels = load_session_data(params)

        session_meg_data[i] = data

    with open(DATA_PATH, "rb") as f:
        data = pickle.load(f)

    print(f"Total data points (with adj): {len(data)}")

    window = np.arange(
        math.floor(WINDOW_LEFT_MS / 1000 * MEG_SR),
        math.ceil(WINDOW_RIGHT_MS / 1000 * MEG_SR) + 1,
    )

    results, alphas = [], []
    for offset in tqdm(window):
        ctx_word_X, y = get_dataset(data, session_meg_data, offset=offset)
        ctx_word_corr, ctx_word_alpha = train_and_evaluate(ctx_word_X, y)

        results.append([ctx_word_corr])
        alphas.append([ctx_word_alpha])

    results_array = np.array(results)
    shifts_ms = window * 1000 / MEG_SR

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"271a_pipeline_validation_{MODEL}_{POOLING}_sub-{SUBJECT}.pkl"

    payload = {
        "model": MODEL,
        "pooling": POOLING,
        "subject": SUBJECT,
        "window_ms": (WINDOW_LEFT_MS, WINDOW_RIGHT_MS),
        "meg_sr": MEG_SR,
        "shifts_ms": shifts_ms,
        "results": results_array,
        "alphas": alphas,
        "fix_alpha": FIX_ALPHA,
        "alphas_grid": ALPHAS,
        "n_splits": N_SPLITS,
        "n_pca_components": N_PCA_COMPONENTS,
    }

    with open(out_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Saved results to {out_path}")
