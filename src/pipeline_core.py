import os
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata, ttest_rel, wilcoxon
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

DATA_DIR = os.environ.get("NOVARTIS_DATA_DIR", "data")
SIDE_TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]


def concordance_index(event_times, predicted_risk, event_observed):
    """
    Exact Harrell's C-index matching lifelines.utils.concordance_index(T, -pred, E).
    Higher predicted_risk => higher risk => expected shorter event_times.
    """
    t = np.asarray(event_times, dtype=np.float64)
    r = np.asarray(predicted_risk, dtype=np.float64)
    e = np.asarray(event_observed, dtype=np.int64)

    # Sort by time ascending
    order = np.argsort(t, kind="mergesort")
    t = t[order]
    r = r[order]
    e = e[order]

    n = len(t)
    event_idx = np.where(e == 1)[0]
    concordant = 0.0
    tied_risk = 0.0
    permissible = 0.0

    # Group by identical event time for exact handling
    i = 0
    while i < len(event_idx):
        j = event_idx[i]
        tj = t[j]
        # Find all indices with time == tj
        k = i
        while k < len(event_idx) and t[event_idx[k]] == tj:
            k += 1
        # All subjects with strictly larger time than tj
        gt_start = np.searchsorted(t, tj, side="right")
        if gt_start < n:
            r_later = r[gt_start:]
            for m in range(i, k):
                rm = r[event_idx[m]]
                diff = rm - r_later
                concordant += np.sum(diff > 0)
                tied_risk += np.sum(diff == 0)
                permissible += len(r_later)
        i = k

    if permissible == 0:
        return 0.5
    return float((concordant + 0.5 * tied_risk) / permissible)


def load_raw_data(data_dir=DATA_DIR, split="train"):
    main = pd.read_csv(os.path.join(data_dir, f"{split}.csv"))
    sides = {}
    folder = os.path.join(data_dir, split)
    for name in SIDE_TABLES:
        path = os.path.join(folder, f"{name}.csv")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            try:
                df = pd.read_csv(path)
                sides[name] = df
            except Exception:
                sides[name] = pd.DataFrame(columns=["USUBJID"])
        else:
            sides[name] = pd.DataFrame(columns=["USUBJID"])
    return main, sides


def breslow_cox_neg_log_lik_and_grad(beta, X, times, events, l2=1.0):
    """
    Exact negative Breslow partial log-likelihood + L2 penalty and analytical gradient.
    Assumes rows are pre-sorted by ascending `times`.
    """
    eta = X @ beta
    # Numerical stability: clip/shift
    eta = np.clip(eta, -20.0, 20.0)
    exp_eta = np.exp(eta)

    # Reverse cumulative sum for risk sets S0 and S1
    rev_exp = exp_eta[::-1]
    cum_exp = np.cumsum(rev_exp)[::-1]
    cum_x_exp = np.cumsum((X * exp_eta[:, None])[::-1], axis=0)[::-1]

    # Map each row to the FIRST index having the same time (Breslow risk set)
    n = len(times)
    first_idx = np.empty(n, dtype=np.int64)
    first_idx[0] = 0
    for i in range(1, n):
        first_idx[i] = first_idx[i - 1] if times[i] == times[i - 1] else i

    ev = events.astype(np.float64)
    s0 = cum_exp[first_idx]
    s1 = cum_x_exp[first_idx]

    ev_mask = ev > 0
    n_ev = max(ev.sum(), 1.0)
    nll = -np.sum(eta[ev_mask] - np.log(np.maximum(s0[ev_mask], 1e-30))) / n_ev
    grad = -np.sum(X[ev_mask] - (s1[ev_mask] / np.maximum(s0[ev_mask, None], 1e-30)), axis=0) / n_ev

    # L2 penalty scaled per event
    nll += 0.5 * l2 * np.dot(beta, beta)
    grad += l2 * beta
    return nll, grad


class RidgeCox:
    """Fast exact L2-penalized Breslow Cox Proportional Hazards model."""
    def __init__(self, l2=0.1, max_iter=200, clip_z=5.0):
        self.l2 = l2
        self.max_iter = max_iter
        self.clip_z = clip_z

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        times = np.asarray(times, dtype=np.float64)
        events = np.asarray(events, dtype=np.int64)

        self.imputer_ = SimpleImputer(strategy="median")
        Xi = self.imputer_.fit_transform(X)
        # Handle all-NaN columns gracefully
        if Xi.shape[1] != X.shape[1]:
            keep = ~np.isnan(X).all(axis=0)
            self.keep_cols_ = keep
            Xi = self.imputer_.fit_transform(X[:, keep])
        else:
            self.keep_cols_ = np.ones(X.shape[1], dtype=bool)

        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(Xi)
        # Zero out constant columns
        self.nonzero_var_ = self.scaler_.scale_ > 1e-8
        Xs = Xs[:, self.nonzero_var_]
        Xs = np.clip(Xs, -self.clip_z, self.clip_z)

        order = np.argsort(times, kind="mergesort")
        Xs_ord = Xs[order]
        t_ord = times[order]
        e_ord = events[order]

        p = Xs_ord.shape[1]
        if p == 0:
            self.beta_ = np.zeros(0)
            return self

        res = minimize(
            breslow_cox_neg_log_lik_and_grad,
            np.zeros(p, dtype=np.float64),
            args=(Xs_ord, t_ord, e_ord, self.l2),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-9},
        )
        self.beta_ = res.x
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_cols_]
        Xi = self.imputer_.transform(X)
        Xs = self.scaler_.transform(Xi)[:, self.nonzero_var_]
        Xs = np.clip(Xs, -self.clip_z, self.clip_z)
        if len(self.beta_) == 0:
            return np.zeros(len(X), dtype=np.float64)
        return Xs @ self.beta_


def make_cv_splits(events, n_splits=5, n_repeats=10, seed=42):
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    X_dummy = np.zeros((len(events), 1))
    return list(rskf.split(X_dummy, events))


def apply_stress_mask(sides_val, val_ids, mode, seed=0):
    """Apply STUDYTYPE=1-like domain shift perturbations to validation side tables."""
    rng = np.random.default_rng(seed)
    out = {k: v.copy() for k, v in sides_val.items()}
    if mode == "mask_ecg_qrs_pr":
        ecg = out["ECG"]
        for c in ["QRSINTERV", "PRINTERV"]:
            if c in ecg.columns:
                ecg[c] = np.nan
    elif mode == "thin_visits":
        for name, day_col in [("VS", "VSTESTDAY"), ("ECOG", "ECOGDAY"), ("ECG", "ECGDAY"),
                              ("QS1", "QSDAY"), ("QS2", "QSDAY")]:
            df = out[name]
            if len(df) == 0 or day_col not in df.columns:
                continue
            # Always keep earliest visit per patient; randomly drop 50% of subsequent visits
            df = df.sort_values(["USUBJID", day_col]).reset_index(drop=True)
            is_first = ~df.duplicated("USUBJID", keep="first")
            keep = is_first | (rng.random(len(df)) > 0.5)
            out[name] = df.loc[keep].reset_index(drop=True)
    elif mode == "hide_history":
        val_ids_arr = np.asarray(val_ids)
        drop_ids = set(val_ids_arr[rng.random(len(val_ids_arr)) < 0.4])
        for name in ["PriorMED", "PriorRAD", "PriorSUR"]:
            df = out[name]
            if len(df) > 0:
                out[name] = df.loc[~df["USUBJID"].isin(drop_ids)].reset_index(drop=True)
    return out


def summarize_scores(name, scores, ref_scores=None):
    scores = np.asarray(scores, dtype=np.float64)
    msg = f"{name:32s} | mean={scores.mean():.5f} std={scores.std():.5f} min={scores.min():.4f} max={scores.max():.4f}"
    if ref_scores is not None:
        ref = np.asarray(ref_scores, dtype=np.float64)
        diff = scores - ref
        wins = np.mean(diff > 0) * 100
        try:
            _, p_val = wilcoxon(diff)
        except Exception:
            p_val = 1.0
        msg += f" | Δ={diff.mean():+.5f} wins={wins:4.1f}% p={p_val:.4g}"
    return msg


if __name__ == "__main__":
    main, sides = load_raw_data(split="train")
    t = main["PROGRESSDAY"].values
    e = main["PROGRESS"].values
    # Quick sanity test of concordance_index
    assert abs(concordance_index([1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 1, 1]) - 1.0) < 1e-12
    assert abs(concordance_index([1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 1, 1]) - 0.0) < 1e-12
    assert abs(concordance_index([1, 2, 3, 4], [2, 2, 2, 2], [1, 1, 1, 1]) - 0.5) < 1e-12
    print("pipeline_core.py self-tests passed! Loaded train:", main.shape, "events:", e.sum())
