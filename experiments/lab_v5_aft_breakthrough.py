from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import rankdata, norm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, make_cv_splits, summarize_scores
from hunt_v4 import build_v4_features
from validate_v4_final import get_trial_invariant_cols
from lab_v5 import EfronElasticNetCox, LogLogisticAFT, TargetTransformModel, build_compact_stability_cols, probit_rank
from tune_v3 import SmoothRankCox
from run_models_and_ensemble import GradientBoostedCox


class ElasticNetLogLogisticAFT:
    """Elastic-Net (Charbonnier L1 + L2) Parametric Log-Logistic AFT (non-proportional hazard!)."""
    def __init__(self, l1=0.05, l2=1.5, eps=1e-4, max_iter=250, use_robust=False, clip_z=5.0):
        self.l1 = l1
        self.l2 = l2
        self.eps = eps
        self.max_iter = max_iter
        self.use_robust = use_robust
        self.clip_z = clip_z

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])
        self.sc_ = RobustScaler() if self.use_robust else StandardScaler()
        Xs = self.sc_.fit_transform(Xi)
        scale = self.sc_.scale_
        self.nz_ = np.isfinite(scale) & (scale > 1e-8)
        Xs = np.clip(Xs[:, self.nz_], -self.clip_z, self.clip_z)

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
            lsp = np.logaddexp(0.0, z)
            sig = 1.0 / (1.0 + np.exp(-z))
            sq = np.sqrt(beta * beta + self.eps)
            nll = -np.sum(e * (z - log_s) - (1.0 + e) * lsp) / n_ev
            nll += 0.5 * self.l2 * np.dot(beta, beta) + self.l1 * np.sum(sq)
            d_nll_dz = -(e - (1.0 + e) * sig) / n_ev
            d_mu = -d_nll_dz / s
            d_b0 = np.sum(d_mu)
            d_beta = Xs.T @ d_mu + self.l2 * beta + self.l1 * (beta / sq)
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
        Xs = np.clip(self.sc_.transform(self.imp_.transform(X))[:, self.nz_], -self.clip_z, self.clip_z)
        return -(self.b0_ + Xs @ self.beta_)


class ElasticNetLogNormalAFT:
    """Elastic-Net Parametric Log-Normal AFT (exact right-censored Gaussian MLE on log T)."""
    def __init__(self, l1=0.05, l2=1.5, eps=1e-4, max_iter=250):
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

        log_t = np.log(np.maximum(np.asarray(times, dtype=np.float64), 1.0))
        e = np.asarray(events, dtype=np.float64)
        n_ev = max(e.sum(), 1.0)
        p = Xs.shape[1]
        log_sqrt2pi = 0.5 * np.log(2.0 * np.pi)

        def obj(params):
            b0 = params[0]
            log_s = np.clip(params[1], -2.0, 2.0)
            s = np.exp(log_s)
            beta = params[2:]
            mu = b0 + Xs @ beta
            z = np.clip((log_t - mu) / s, -8.0, 8.0)
            # Event: -log(phi(z)/s) = log_s + log_sqrt2pi + 0.5*z^2
            # Censored: -log(1 - Phi(z)) = -log(Phi(-z))
            log_S = np.log(np.maximum(ndtr(-z), 1e-30))
            pdf_z = np.exp(-0.5 * z * z - log_sqrt2pi)
            mills = pdf_z / np.maximum(ndtr(-z), 1e-12)  # inverse Mills ratio = d(-log S)/dz
            nll = np.sum(e * (log_s + log_sqrt2pi + 0.5 * z * z) - (1.0 - e) * log_S) / n_ev
            sq = np.sqrt(beta * beta + self.eps)
            nll += 0.5 * self.l2 * np.dot(beta, beta) + self.l1 * np.sum(sq)
            d_nll_dz = (e * z + (1.0 - e) * mills) / n_ev
            d_mu = -d_nll_dz / s
            d_b0 = np.sum(d_mu)
            d_beta = Xs.T @ d_mu + self.l2 * beta + self.l1 * (beta / sq)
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


class GradientBoostedLogLogisticAFT:
    """Custom exact non-PH Gradient-Boosted Log-Logistic AFT trees! Returns -mu (higher = higher risk)."""
    def __init__(self, n_estimators=160, learning_rate=0.03, max_depth=2, min_samples_leaf=25,
                 subsample=0.75, colsample=0.40, scale=0.85, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.colsample = colsample
        self.scale = scale
        self.seed = seed

    def fit(self, X, times, events):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])

        log_t = np.log(np.maximum(np.asarray(times, dtype=np.float64), 1.0))
        e = np.asarray(events, dtype=np.float64)
        n, p = Xi.shape
        self.mu0_ = float(np.median(log_t))
        mu = np.full(n, self.mu0_, dtype=np.float64)
        self.trees_ = []
        self.cols_ = []

        for _ in range(self.n_estimators):
            z = np.clip((log_t - mu) / self.scale, -15.0, 15.0)
            sig = 1.0 / (1.0 + np.exp(-z))
            # Negative gradient w.r.t. mu: -d(nll)/d(mu) = -(e - (1+e)*sig)/s = ((1+e)*sig - e)/s
            # Wait check sign: if event (e=1) happened early (z < 0, sig < 0.5), we want mu SMALLER!
            # (1+1)*0.2 - 1 = -0.6 < 0 => moves mu DOWN! Exact!
            grad = ((1.0 + e) * sig - e) / self.scale
            r_idx = rng.choice(n, size=max(10, int(self.subsample * n)), replace=False)
            c_idx = rng.choice(p, size=max(1, int(self.colsample * p)), replace=False)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 1_000_000))
            )
            tree.fit(Xi[r_idx][:, c_idx], grad[r_idx])
            pred = tree.predict(Xi[:, c_idx])
            mu += self.learning_rate * pred
            self.trees_.append(tree)
            self.cols_.append(c_idx)
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xi = self.imp_.transform(X)
        mu = np.full(len(Xi), self.mu0_, dtype=np.float64)
        for tree, c_idx in zip(self.trees_, self.cols_):
            mu += self.learning_rate * tree.predict(Xi[:, c_idx])
        return -mu


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    v4, _ = build_v4_features(tr, sides)
    ti_cols = get_trial_invariant_cols(v4.columns.tolist())
    X = v4[ti_cols].values.astype(np.float64)
    n = len(splits)

    def ev(name, fn):
        sc = np.zeros(n)
        ps = []
        for fi, (tr_idx, va_idx) in enumerate(splits):
            p = np.nan_to_num(fn(fi).fit(X[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X[va_idx]), nan=0.0)
            ps.append(p)
            sc[fi] = concordance_index(t[va_idx], p, e[va_idx])
        return sc, ps

    print("=== 1. LOG-LOGISTIC & LOG-NORMAL AFT TUNING (50 FOLDS, TRIAL-INVARIANT 223f) ===")
    ref, p_ll_ref = ev("LL_AFT l2=2.5", lambda fi: LogLogisticAFT(l2=2.5))
    print(summarize_scores("REF LogLogAFT (l2=2.5)", ref))

    best_ll = (ref.mean(), "REF", p_ll_ref)
    for l1, l2 in [(0.0, 4.0), (0.0, 6.0), (0.05, 1.0), (0.08, 0.8), (0.12, 0.6), (0.16, 0.5), (0.20, 0.4), (0.25, 0.3), (0.15, 1.5)]:
        sc, ps = ev(f"LL l1={l1} l2={l2}", lambda fi, l1=l1, l2=l2: ElasticNetLogLogisticAFT(l1=l1, l2=l2))
        print(summarize_scores(f"EN-LogLogAFT l1={l1:<4} l2={l2:<3}", sc, ref))
        if sc.mean() > best_ll[0]:
            best_ll = (sc.mean(), f"l1={l1},l2={l2}", ps)

    print("\n=== 2. LOG-NORMAL AFT (EXACT RIGHT-CENSORED GAUSSIAN MLE) ===")
    s_ln1, p_ln1 = ev("LN l1=0.08 l2=0.8", lambda fi: ElasticNetLogNormalAFT(l1=0.08, l2=0.8))
    print(summarize_scores("EN-LogNormAFT l1=.08 l2=.8", s_ln1, ref))
    s_ln2, p_ln2 = ev("LN l1=0.14 l2=0.5", lambda fi: ElasticNetLogNormalAFT(l1=0.14, l2=0.5))
    print(summarize_scores("EN-LogNormAFT l1=.14 l2=.5", s_ln2, ref))
    s_ln3, p_ln3 = ev("LN l1=0.20 l2=0.3", lambda fi: ElasticNetLogNormalAFT(l1=0.20, l2=0.3))
    print(summarize_scores("EN-LogNormAFT l1=.20 l2=.3", s_ln3, ref))

    print("\n=== 3. CUSTOM GRADIENT-BOOSTED LOG-LOGISTIC AFT TREES (3 seeds) ===")
    s_gbll = np.zeros(n); p_gbll = []
    s_gbll_s2 = np.zeros(n); p_gbll_s2 = []
    p_ef, p_rk, p_gbc, p_rf = [], [], [], []
    for fi, (tr_idx, va_idx) in enumerate(splits):
        Xtr, Xva, ttr, etr, tva, eva = X[tr_idx], X[va_idx], t[tr_idx], e[tr_idx], t[va_idx], e[va_idx]
        p = np.mean([GradientBoostedLogLogisticAFT(n_estimators=180, learning_rate=0.03, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.38, scale=0.85, seed=42+fi+1000*s).fit(Xtr, ttr, etr).predict_risk(Xva) for s in range(3)], axis=0)
        p_gbll.append(p); s_gbll[fi] = concordance_index(tva, p, eva)
        p2 = np.mean([GradientBoostedLogLogisticAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=30, subsample=0.75, colsample=0.32, scale=0.85, seed=542+fi+1000*s).fit(Xtr, ttr, etr).predict_risk(Xva) for s in range(3)], axis=0)
        p_gbll_s2.append(p2); s_gbll_s2[fi] = concordance_index(tva, p2, eva)
        p_ef.append(EfronElasticNetCox(l1=0.09, l2=0.4).fit(Xtr, ttr, etr).predict_risk(Xva))
        p_rk.append(SmoothRankCox(l1=0.07, l2=0.5, temp=0.5, max_pairs=8000, seed=42+fi).fit(Xtr, ttr, etr).predict_risk(Xva))
        p_gbc.append(np.mean([GradientBoostedCox(n_estimators=145, learning_rate=0.025, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.38, seed=42+fi+1000*s).fit(Xtr, ttr, etr).predict_risk(Xva) for s in range(2)], axis=0))
        p_rf.append(TargetTransformModel(target="km", model="rf", seed=42+fi).fit(Xtr, ttr, etr).predict_risk(Xva))

    print(summarize_scores("GBDT LogLogAFT (d=2, 3s)", s_gbll, ref))
    print(summarize_scores("GBDT LogLogAFT (d=3, 3s)", s_gbll_s2, ref))

    print(f"\nBest EN-LogLogAFT: {best_ll[1]} -> {best_ll[0]:.5f}")
    print("\n=== 4. V5 ULTIMATE PROBIT-RANK ENSEMBLES ===")
    def ens(label, plist, weights, probit=True):
        w = np.asarray(weights) / np.sum(weights)
        fn = probit_rank if probit else (lambda a: rankdata(a) / len(a))
        sc = np.zeros(n)
        for fi, (_, va_idx) in enumerate(splits):
            b = sum(wi * fn(p[fi]) for wi, p in zip(w, plist))
            sc[fi] = concordance_index(t[va_idx], b, e[va_idx])
        print(summarize_scores(label, sc, ref))

    p_llb = best_ll[2]
    p_lnb = p_ln2 if s_ln2.mean() >= s_ln1.mean() else p_ln1
    ens("V5_ULT_A: LL+LN+Ef+Rk+GBLL2+GBC", [p_llb, p_lnb, p_ef, p_rk, p_gbll, p_gbc], [0.22, 0.16, 0.14, 0.12, 0.22, 0.14], True)
    ens("V5_ULT_B: +GBLL3+KM_RF (PROBIT)", [p_llb, p_lnb, p_ef, p_rk, p_gbll, p_gbll_s2, p_gbc, p_rf], [0.18, 0.14, 0.12, 0.10, 0.16, 0.10, 0.12, 0.08], True)
    ens("V5_ULT_C: pure AFT+GBLL (PROBIT)", [p_llb, p_lnb, p_gbll, p_gbll_s2], [0.30, 0.25, 0.25, 0.20], True)
    ens("V5_ULT_D: 50%AFT-Lin+50%Tree", [p_llb, p_lnb, p_ef, p_gbll, p_gbll_s2, p_gbc, p_rf], [0.20, 0.15, 0.15, 0.18, 0.10, 0.14, 0.08], True)


if __name__ == "__main__":
    main()
