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
N_SPLITS = 30
N_ITERATIONS = 10
SAMPLING_SEED = 42
(WINDOW_LEFT_MS, WINDOW_RIGHT_MS) = (-100, 1000)


FIX_ALPHA = False

CV = 5
ALPHAS = np.logspace(-1, 6, 20)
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


def get_with_adj_dataset(data, session_meg_data, offset):
    X_with_adj, X_adj_removed, y = [], [], []
    for d in data:
        meg_data = session_meg_data[d["session"]]
        meg = get_meg_data_at_offset(d["meg_onset"], meg_data, offset)

        if meg is not None:
            X_with_adj.append(d["ctx_noun_embedding"])
            X_adj_removed.append(d["ctx_noun_no_adj_embedding"])
            y.append(meg)

    return (
        np.array(X_with_adj, dtype=np.float32),
        np.array(X_adj_removed, dtype=np.float32),
        np.array(y, dtype=np.float32),
    )


def get_no_adj_dataset(data, session_meg_data, offset):
    X, y = [], []
    for d in data:
        meg_data = session_meg_data[d["session"]]
        meg = get_meg_data_at_offset(d["meg_onset"], meg_data, offset)

        if meg is not None:
            X.append(d["ctx_noun_embedding"])
            y.append(meg)

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
    )


def train_and_evaluate(X_with_adj, X_adj_removed, y_with_adj, X_no_adj, y_no_adj):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    alphas = []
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

        if not FIX_ALPHA:
            best_alphas = model.best_alphas_
            if hasattr(best_alphas, "cpu"):
                best_alphas = best_alphas.cpu().numpy()
            alphas.append(np.asarray(best_alphas))

        def eval_corr(X_test_raw, y_test):
            X_test = pca.transform(scaler.transform(X_test_raw))
            pred = y_scaler.inverse_transform(model.predict(X_test))
            return np.array(
                [np.corrcoef(y_test[:, ch], pred[:, ch])[0, 1] for ch in range(y_test.shape[1])]
            )

        y_test_with_adj = y_with_adj[test_adj_idx]
        fold_corr_with_adj.append(eval_corr(X_with_adj[test_adj_idx], y_test_with_adj))
        fold_corr_adj_removed.append(eval_corr(X_adj_removed[test_adj_idx], y_test_with_adj))
        fold_corr_without_adj.append(eval_corr(X_no_adj[test_noadj_idx], y_no_adj[test_noadj_idx]))

    return (
        np.stack(fold_corr_with_adj),
        np.stack(fold_corr_adj_removed),
        np.stack(fold_corr_without_adj),
        alphas,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--pooling", type=int, default=DEFAULT_POOLING)
    args = parser.parse_args()

    SUBJECT = f"{args.subject:03d}"
    POOLING = args.pooling
    DATA_PATH = Path(__file__).parent / f"noun_dataset_fixed_{MODEL}_{POOLING}_sub-{SUBJECT}.pkl"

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
    alphas_iter = []

    for iteration in range(N_ITERATIONS):
        no_adj_sampled = sampled_no_adj_per_iter[iteration]

        scores_with_adj_offsets = []
        scores_adj_removed_offsets = []
        scores_without_adj_offsets = []
        alphas_offsets = []

        for offset in tqdm(window, desc=f"Iter {iteration + 1}/{N_ITERATIONS}"):
            X_with_adj, X_adj_removed, y_with_adj = get_with_adj_dataset(
                with_adj_data, session_meg_data, offset=offset
            )
            X_no_adj, y_no_adj = get_no_adj_dataset(
                no_adj_sampled, session_meg_data, offset=offset
            )

            c_wadj, c_arem, c_woadj, alphas = train_and_evaluate(
                X_with_adj=X_with_adj,
                X_adj_removed=X_adj_removed,
                y_with_adj=y_with_adj,
                X_no_adj=X_no_adj,
                y_no_adj=y_no_adj,
            )

            scores_with_adj_offsets.append(c_wadj)
            scores_adj_removed_offsets.append(c_arem)
            scores_without_adj_offsets.append(c_woadj)
            alphas_offsets.append(alphas)

        scores_with_adj_iter.append(np.stack(scores_with_adj_offsets))
        scores_adj_removed_iter.append(np.stack(scores_adj_removed_offsets))
        scores_without_adj_iter.append(np.stack(scores_without_adj_offsets))
        alphas_iter.append(alphas_offsets)

    # Stack to (n_iterations, n_offsets, n_folds, n_channels)
    scores_with_adj = np.stack(scores_with_adj_iter)
    scores_adj_removed = np.stack(scores_adj_removed_iter)
    scores_without_adj = np.stack(scores_without_adj_iter)

    # Aggregated curves: mean across iterations, folds, channels -> (n_offsets, 3)
    results = np.stack(
        [
            scores_with_adj.mean(axis=(0, 2, 3)),
            scores_adj_removed.mean(axis=(0, 2, 3)),
            scores_without_adj.mean(axis=(0, 2, 3)),
        ],
        axis=1,
    )

    shifts_ms = window * 1000 / MEG_SR

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"272_adj_impact_{MODEL}_{POOLING}_sub-{SUBJECT}.pkl"

    payload = {
        "model": MODEL,
        "pooling": POOLING,
        "subject": SUBJECT,
        "window_ms": (WINDOW_LEFT_MS, WINDOW_RIGHT_MS),
        "meg_sr": MEG_SR,
        "shifts_ms": shifts_ms,
        "results": results,
        "scores": {
            "with_adj": scores_with_adj,
            "adj_removed": scores_adj_removed,
            "without_adj": scores_without_adj,
        },
        "alphas": alphas_iter,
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
