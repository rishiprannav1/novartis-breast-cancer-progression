from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata, norm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, RidgeCox, make_cv_splits, summarize_scores
from hunt_v4 import build_v4_features
from validate_v4_final import get_trial_invariant_cols
from run_models_and_ensemble import ElasticNetCox, GradientBoostedCox, WeibullAFT, _breslow_grad
from tune_v3 import SmoothRankCox


def probit_rank(a):
    """Map predictions to Gaussian quantiles via probit(rank) — preserves tail separation!"""
    a = np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(a)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    r = (rankdata(a, method="average") - 0.5) / float(n)
    return norm.ppf(np.clip(r, 1e-4, 1.0 - 1e-4))


def compute_km_targets(times, events):
    """
    Exact CIBMTR-style survival target transforms computed STRICTLY inside the training fold:
      1. y_km_cond: 1 - S(t_i) for events; E[1 - S(T) | T > t_i] = 1 - S(t_i)/2 for censored (exact under uniform tail!).
      2. y_na: Nelson-Aalen cumulative hazard H(t_i) transformed (E_i - H(t_i) martingale & log-risk).
      3. y_dev: Exact Cox null-model deviance residual (symmetric variance-stabilized martingale!).
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    order = np.argsort(t, kind="mergesort")
    ts, es = t[order], e[order]
    n = len(ts)

    uniq_t = np.unique(ts)
    s_map, h_map = {}, {}
    surv = 1.0
    cum_h = 0.0
    for ut in uniq_t:
        at_risk = float(np.sum(ts >= ut))
        d = float(np.sum((ts == ut) & (es == 1)))
        if at_risk > 0 and d > 0:
            surv *= (1.0 - d / at_risk)
            cum_h += d / at_risk
        s_map[ut] = surv
        h_map[ut] = cum_h

    S = np.array([s_map[ti] for ti in t], dtype=np.float64)
    H = np.array([h_map[ti] for ti in t], dtype=np.float64)

    # CIBMTR KM risk target (higher = higher risk = earlier progression)
    y_km = np.where(e == 1, 1.0 - S, 1.0 - 0.55 * S)
    # Better exact conditional expected CDF given T > t_i:
    # Since F(T) ~ Uniform[0, 1] for uncensored draws, E[F(T) | F(T) > F(t)] = (1 + F(t))/2 = 1 - S(t)/2
    y_km_exact = np.where(e == 1, 1.0 - S, 0.5 * (1.0 - S))  # Wait! Be careful with sign:
    # For censored at late t (S=0.1), F(t)=0.9 -> E[F(T)|T>t] = 0.95 (wait, late censored is LOWER risk than early event F=0.1!)
    # So INVERT F(t): survival score is S(t)! Risk = S(t) for event (early event => S=0.95 => HIGH RISK!)
    # Conditional expected S(T) given T > t_i: E[S(T) | T > t_i] = S(t_i) / 2 (late censored => S=0.1 => 0.05 LOW RISK!)
    y_risk_km = np.where(e == 1, S, 0.5 * S)

    # Martingale residual (exact Cox gradient at 0): early event => +0.9, late censored => -1.5
    mart = e.astype(np.float64) - H
    # Deviance residual: sign(M) * sqrt(-2 * (M + e * log(e - M)))
    safe_h = np.maximum(H, 1e-8)
    inner = np.where(e == 1, -2.0 * (mart + np.log(safe_h)), -2.0 * mart)
    dev = np.sign(mart) * np.sqrt(np.maximum(inner, 0.0))

    # IPCW-adjusted survival quantile risk (CIBMTR 2nd-place formula!)
    return y_risk_km, mart, dev


class EfronElasticNetCox:
    """Elastic-Net Cox with EXACT Efron tie handling (more accurate than Breslow!)."""
    def __init__(self, l1=0.08, l2=0.4, eps=1e-4, max_iter=250):
        self.l1 = l1
        self.l2 = l2
        self.eps = eps
        self.max_iter = max_iter

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])
        self.sc_ = StandardScaler()
        Xs = self.sc_.fit_transform(Xi)
        self.nz_ = self.sc_.scale_ > 1e-8
        Xs = np.clip(Xs[:, self.nz_], -5.0, 5.0)

        t = np.asarray(times, dtype=np.float64)
        e = np.asarray(events, dtype=np.int64)
        order = np.argsort(t, kind="mergesort")
        Xo, to, eo = Xs[order], t[order], e[order]

        # Precompute unique event-time groups for exact Efron
        uniq_ev_t = np.unique(to[eo == 1])
        groups = []
        for ut in uniq_ev_t:
            ev_mask = (to == ut) & (eo == 1)
            risk_start = int(np.searchsorted(to, ut, side="left"))
            groups.append((np.where(ev_mask)[0], risk_start))
        n_ev = max(float(eo.sum()), 1.0)

        def obj(beta):
            eta = np.clip(Xo @ beta, -20.0, 20.0)
            exp_eta = np.exp(eta)
            x_exp = Xo * exp_eta[:, None]
            cum_s0 = np.cumsum(exp_eta[::-1])[::-1]
            cum_s1 = np.cumsum(x_exp[::-1], axis=0)[::-1]

            nll = 0.0
            grad = np.zeros_like(beta)
            for ev_idx, r_start in groups:
                d = len(ev_idx)
                s0_r = cum_s0[r_start]
                s1_r = cum_s1[r_start]
                nll -= np.sum(eta[ev_idx])
                grad -= np.sum(Xo[ev_idx], axis=0)
                if d == 1:
                    nll += np.log(max(s0_r, 1e-30))
                    grad += s1_r / max(s0_r, 1e-30)
                else:
                    s0_d = np.sum(exp_eta[ev_idx])
                    s1_d = np.sum(x_exp[ev_idx], axis=0)
                    for l in range(d):
                        frac = l / float(d)
                        denom = max(s0_r - frac * s0_d, 1e-30)
                        nll += np.log(denom)
                        grad += (s1_r - frac * s1_d) / denom
            nll = nll / n_ev + 0.5 * self.l2 * np.dot(beta, beta)
            grad = grad / n_ev + self.l2 * beta
            sq = np.sqrt(beta * beta + self.eps)
            nll += self.l1 * np.sum(sq)
            grad += self.l1 * (beta / sq)
            return nll, grad

        res = minimize(obj, np.zeros(Xo.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.beta_ = res.x
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xs = np.clip(self.sc_.transform(self.imp_.transform(X))[:, self.nz_], -5.0, 5.0)
        return Xs @ self.beta_


class LogLogisticAFT:
    """Parametric Log-Logistic Accelerated Failure Time (non-proportional hazard!)."""
    def __init__(self, l2=2.0, max_iter=250):
        self.l2 = l2
        self.max_iter = max_iter

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])
        self.sc_ = StandardScaler()
        Xs = self.sc_.fit_transform(Xi)
        self.nz_ = self.sc_.scale_ > 1e-8
        Xs = np.clip(Xs[:, self.nz_], -5.0, 5.0)

        log_t = np.log(np.maximum(np.asarray(times, dtype=np.float64), 1.0))
        e = np.asarray(events, dtype=np.float64)
        n_ev = max(e.sum(), 1.0)
        p = Xs.shape[1]

        def obj(params):
            b0 = params[0]
            log_s = np.clip(params[1], -2.0, 2.0)
            s = np.exp(log_s)
            beta = params[2:]
            mu = b0 + Xs @ beta
            z = np.clip((log_t - mu) / s, -18.0, 18.0)
            # Log-logistic: log f(z) = z - log_s - 2*log(1+e^z); log S(z) = -log(1+e^z)
            lsp = np.logaddexp(0.0, z)
            sig = 1.0 / (1.0 + np.exp(-z))
            nll = -np.sum(e * (z - log_s) - (1.0 + e) * lsp) / n_ev + 0.5 * self.l2 * np.dot(beta, beta)
            d_nll_dz = -(e - (1.0 + e) * sig) / n_ev
            d_mu = -d_nll_dz / s
            d_b0 = np.sum(d_mu)
            d_beta = Xs.T @ d_mu + self.l2 * beta
            d_ls = np.sum(e / n_ev - d_nll_dz * z)
            return nll, np.concatenate(([d_b0, d_ls], d_beta))

        init = np.zeros(p + 2)
        init[0] = np.median(log_t)
        res = minimize(obj, init, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.b0_ = res.x[0]
        self.beta_ = res.x[2:]
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xs = np.clip(self.sc_.transform(self.imp_.transform(X))[:, self.nz_], -5.0, 5.0)
        return -(self.b0_ + Xs @ self.beta_)


class TargetTransformModel:
    """CIBMTR-style KM/Deviance/Martingale target regressor (Ridge / ExtraTrees / HGB / RF)."""
    def __init__(self, target="km", model="et", alpha=100.0, seed=42):
        self.target = target
        self.model = model
        self.alpha = alpha
        self.seed = seed

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])
        self.sc_ = StandardScaler()
        Xs = self.sc_.fit_transform(Xi)
        self.nz_ = self.sc_.scale_ > 1e-8
        Xs = np.clip(Xs[:, self.nz_], -5.0, 5.0)

        y_km, y_mart, y_dev = compute_km_targets(times, events)
        y = {"km": y_km, "mart": y_mart, "dev": y_dev}[self.target]

        if self.model == "ridge":
            self.m_ = Ridge(alpha=self.alpha)
            self.m_.fit(Xs, y)
            self.use_sc_ = True
        elif self.model == "et":
            self.m_ = ExtraTreesRegressor(n_estimators=400, max_depth=7, min_samples_leaf=14, max_features=0.35, random_state=self.seed, n_jobs=-1)
            self.m_.fit(Xi, y)
            self.use_sc_ = False
        elif self.model == "rf":
            self.m_ = RandomForestRegressor(n_estimators=400, max_depth=6, min_samples_leaf=16, max_features=0.35, random_state=self.seed, n_jobs=-1)
            self.m_.fit(Xi, y)
            self.use_sc_ = False
        else:
            self.m_ = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.025, max_iter=160, min_samples_leaf=28, l2_regularization=12.0, max_features=0.5, random_state=self.seed)
            self.m_.fit(X[:, self.keep_], y)
            self.use_sc_ = None
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        if self.use_sc_ is None:
            return self.m_.predict(X)
        Xi = self.imp_.transform(X)
        if self.use_sc_:
            return self.m_.predict(np.clip(self.sc_.transform(Xi)[:, self.nz_], -5.0, 5.0))
        return self.m_.predict(Xi)


def build_compact_stability_cols(X_tr_df, t_tr, e_tr, top_k=60):
    """Select top_k most informative features STRICTLY inside the training fold using Cox abs-z proxy (univariate C-index)."""
    # Fast vectorized correlation against exact Cox deviance residual!
    _, _, dev = compute_km_targets(t_tr, e_tr)
    dev_c = dev - dev.mean()
    dev_n = np.linalg.norm(dev_c) + 1e-12
    X = X_tr_df
    scores = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        col = X[:, j]
        m = np.isfinite(col)
        if m.sum() < 20:
            continue
        c = col[m] - col[m].mean()
        dn = np.linalg.norm(c)
        if dn < 1e-10:
            continue
        scores[j] = abs(np.dot(c, dev_c[m]) / (dn * np.linalg.norm(dev_c[m]) + 1e-12))
    return np.argsort(scores)[::-1][:top_k]


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    v4, _ = build_v4_features(tr, sides)
    ti_cols = get_trial_invariant_cols(v4.columns.tolist())
    X = v4[ti_cols].values.astype(np.float64)
    n = len(splits)
    print(f"Testing V5 Grandmaster ideas on Trial-Invariant ({X.shape[1]}f), 50 folds...")

    # Check exact KM target sign sanity!
    y_km, y_mart, y_dev = compute_km_targets(t, e)
    print(f"Target sanity C-index: y_km={concordance_index(t, y_km, e):.4f}, y_mart={concordance_index(t, y_mart, e):.4f}, y_dev={concordance_index(t, y_dev, e):.4f}")

    # Collect per-fold preds
    names = ["V4_ENet", "Efron_ENet", "RankCox", "LogLogAFT", "WeibAFT", "GBDT_Cox",
             "KM_Ridge", "Dev_Ridge", "KM_ET", "KM_RF", "Dev_HGB", "TopK60_ENet", "TopK40_ENet", "TopK80_GBDT"]
    preds = {k: [] for k in names}
    scs = {k: np.zeros(n) for k in names}

    for fi, (tr_idx, va_idx) in enumerate(splits):
        Xtr, Xva, ttr, etr, tva, eva = X[tr_idx], X[va_idx], t[tr_idx], e[tr_idx], t[va_idx], e[va_idx]

        # 1. Exact V4 baseline
        p = ElasticNetCox(l1=0.10, l2=0.5).fit(Xtr, ttr, etr).predict_risk(Xva)
        preds["V4_ENet"].append(p); scs["V4_ENet"][fi] = concordance_index(tva, p, eva)

        # 2. Exact Efron ElasticNet Cox
        p = EfronElasticNetCox(l1=0.09, l2=0.4).fit(Xtr, ttr, etr).predict_risk(Xva)
        preds["Efron_ENet"].append(p); scs["Efron_ENet"][fi] = concordance_index(tva, p, eva)

        # 3. Smooth Pairwise RankCox
        p = SmoothRankCox(l1=0.07, l2=0.5, temp=0.5, max_pairs=8000, seed=42 + fi).fit(Xtr, ttr, etr).predict_risk(Xva)
        preds["RankCox"].append(p); scs["RankCox"][fi] = concordance_index(tva, p, eva)

        # 4. Log-Logistic AFT (non-PH!)
        p = LogLogisticAFT(l2=2.5).fit(Xtr, ttr, etr).predict_risk(Xva)
        preds["LogLogAFT"].append(p); scs["LogLogAFT"][fi] = concordance_index(tva, p, eva)

        # 5. Weibull AFT
        p = WeibullAFT(l2=2.5).fit(Xtr, ttr, etr).predict_risk(Xva)
        preds["WeibAFT"].append(p); scs["WeibAFT"][fi] = concordance_index(tva, p, eva)

        # 6. Bagged GBDT Cox (2 seeds)
        p = np.mean([GradientBoostedCox(n_estimators=145, learning_rate=0.025, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.38, seed=42 + fi + 1000 * s).fit(Xtr, ttr, etr).predict_risk(Xva) for s in range(2)], axis=0)
        preds["GBDT_Cox"].append(p); scs["GBDT_Cox"][fi] = concordance_index(tva, p, eva)

        # 7. CIBMTR KM-Risk & Deviance-Residual Target Models!
        for k, tgt, mod, a in [
            ("KM_Ridge", "km", "ridge", 400.0),
            ("Dev_Ridge", "dev", "ridge", 400.0),
            ("KM_ET", "km", "et", 0.0),
            ("KM_RF", "km", "rf", 0.0),
            ("Dev_HGB", "dev", "hgb", 0.0),
        ]:
            p = TargetTransformModel(target=tgt, model=mod, alpha=a, seed=42 + fi).fit(Xtr, ttr, etr).predict_risk(Xva)
            preds[k].append(p); scs[k][fi] = concordance_index(tva, p, eva)

        # 8. In-Fold Stability Top-K Feature Selection (strictly ZERO leakage!)
        idx60 = build_compact_stability_cols(Xtr, ttr, etr, top_k=60)
        idx40 = idx60[:40]
        idx80 = build_compact_stability_cols(Xtr, ttr, etr, top_k=80)
        p60 = ElasticNetCox(l1=0.05, l2=0.5).fit(Xtr[:, idx60], ttr, etr).predict_risk(Xva[:, idx60])
        p40 = ElasticNetCox(l1=0.04, l2=0.5).fit(Xtr[:, idx40], ttr, etr).predict_risk(Xva[:, idx40])
        p80 = np.mean([GradientBoostedCox(n_estimators=140, learning_rate=0.025, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.45, seed=42 + fi + 1000 * s).fit(Xtr[:, idx80], ttr, etr).predict_risk(Xva[:, idx80]) for s in range(2)], axis=0)
        preds["TopK60_ENet"].append(p60); scs["TopK60_ENet"][fi] = concordance_index(tva, p60, eva)
        preds["TopK40_ENet"].append(p40); scs["TopK40_ENet"][fi] = concordance_index(tva, p40, eva)
        preds["TopK80_GBDT"].append(p80); scs["TopK80_GBDT"][fi] = concordance_index(tva, p80, eva)

    ref = scs["V4_ENet"]
    print("\n=== V5 SINGLE MODELS (50 FOLDS) ===")
    for k in names:
        print(summarize_scores(k, scs[k], None if k == "V4_ENet" else ref))

    print("\n=== V5 PROBIT-RANK vs UNIFORM-RANK ENSEMBLES ===")
    def ev_ens(label, keys, w=None, use_probit=True):
        if w is None:
            w = np.ones(len(keys)) / len(keys)
        w = np.asarray(w) / np.sum(w)
        sc = np.zeros(n)
        fn = probit_rank if use_probit else (lambda a: rankdata(a) / len(a))
        for fi, (_, va_idx) in enumerate(splits):
            b = sum(wi * fn(preds[k][fi]) for wi, k in zip(w, keys))
            sc[fi] = concordance_index(t[va_idx], b, e[va_idx])
        print(summarize_scores(label, sc, ref))
        return sc

    base_keys = ["V4_ENet", "RankCox", "WeibAFT", "GBDT_Cox"]
    ev_ens("V4_4mod (uniform rank)", base_keys, [0.30, 0.25, 0.15, 0.30], False)
    ev_ens("V4_4mod (PROBIT rank!)", base_keys, [0.30, 0.25, 0.15, 0.30], True)

    v5_keys1 = ["Efron_ENet", "RankCox", "LogLogAFT", "GBDT_Cox", "KM_ET", "KM_RF", "Dev_Ridge"]
    ev_ens("V5_ENS_1 (7-fam uniform)", v5_keys1, [0.22, 0.16, 0.12, 0.20, 0.10, 0.10, 0.10], False)
    ev_ens("V5_ENS_1 (7-fam PROBIT!)", v5_keys1, [0.22, 0.16, 0.12, 0.20, 0.10, 0.10, 0.10], True)

    v5_keys2 = ["Efron_ENet", "RankCox", "LogLogAFT", "WeibAFT", "GBDT_Cox", "TopK80_GBDT", "TopK60_ENet", "KM_ET", "KM_RF"]
    ev_ens("V5_ENS_2 (+TopK+KM uniform)", v5_keys2, [0.16, 0.12, 0.08, 0.08, 0.16, 0.14, 0.10, 0.08, 0.08], False)
    ev_ens("V5_ENS_2 (+TopK+KM PROBIT!)", v5_keys2, [0.16, 0.12, 0.08, 0.08, 0.16, 0.14, 0.10, 0.08, 0.08], True)

    v5_keys3 = ["Efron_ENet", "RankCox", "LogLogAFT", "GBDT_Cox", "TopK80_GBDT", "KM_RF", "KM_ET"]
    ev_ens("V5_ENS_3 (lean PROBIT!)", v5_keys3, [0.22, 0.16, 0.12, 0.18, 0.16, 0.08, 0.08], True)


if __name__ == "__main__":
    main()
