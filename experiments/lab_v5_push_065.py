from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, make_cv_splits, summarize_scores
from hunt_v4 import build_v4_features
from validate_v4_final import get_trial_invariant_cols
from lab_v5 import probit_rank, EfronElasticNetCox
from lab_v5_aft_breakthrough import ElasticNetLogLogisticAFT, ElasticNetLogNormalAFT, GradientBoostedLogLogisticAFT


class GradientBoostedLogNormalAFT:
    """Custom exact non-PH Gradient-Boosted Log-Normal AFT trees (inverse Mills ratio!). Returns -mu."""
    def __init__(self, n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=28,
                 subsample=0.75, colsample=0.32, scale=0.95, seed=42):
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
        log_sqrt2pi = 0.5 * np.log(2.0 * np.pi)
        self.trees_ = []
        self.cols_ = []

        for _ in range(self.n_estimators):
            z = np.clip((log_t - mu) / self.scale, -7.0, 7.0)
            pdf_z = np.exp(-0.5 * z * z - log_sqrt2pi)
            mills = pdf_z / np.maximum(ndtr(-z), 1e-10)
            # Negative gradient w.r.t. mu = d_nll_dz / scale (positive moves mu UP, negative moves mu DOWN!)
            grad = (e * z + (1.0 - e) * mills) / self.scale
            r_idx = rng.choice(n, size=max(10, int(self.subsample * n)), replace=False)
            c_idx = rng.choice(p, size=max(1, int(self.colsample * p)), replace=False)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 1_000_000))
            )
            tree.fit(Xi[r_idx][:, c_idx], grad[r_idx])
            mu += self.learning_rate * tree.predict(Xi[:, c_idx])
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
    t = tr["PROGRESSDAY"].values.astype(np.float64)
    e = tr["PROGRESS"].values.astype(np.int64)
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    v4, g = build_v4_features(tr, sides)
    ti_cols = get_trial_invariant_cols(v4.columns.tolist())
    X_ti = v4[ti_cols].values.astype(np.float64)
    X_full = v4.values.astype(np.float64)
    n = len(splits)

    def ev(name, Xm, t_use, fn):
        sc = np.zeros(n)
        ps = []
        for fi, (tr_idx, va_idx) in enumerate(splits):
            p = np.nan_to_num(fn(fi).fit(Xm[tr_idx], t_use[tr_idx], e[tr_idx]).predict_risk(Xm[va_idx]), nan=0.0)
            ps.append(p)
            sc[fi] = concordance_index(t[va_idx], p, e[va_idx])
        return sc, ps

    print("=== 1. FINE TUNING EN-LogLogAFT & EN-LogNormAFT + LANDMARK OFFSET (50 FOLDS) ===")
    ref, p_ll0 = ev("ref", X_ti, t, lambda fi: ElasticNetLogLogisticAFT(l1=0.05, l2=1.0))
    print(summarize_scores("REF LL (t-0,  l1=.05, l2=1.0)", ref))

    # Test landmark offsets: t - 50, t - 80, t - 99 (true post-landmark residual time!)
    for off in [50.0, 80.0, 99.0]:
        t_off = np.maximum(t - off, 1.0)
        sc, _ = ev(f"LL off={off}", X_ti, t_off, lambda fi: ElasticNetLogLogisticAFT(l1=0.05, l2=1.0))
        print(summarize_scores(f"LL (t-{int(off):2d}, l1=.05, l2=1.0)", sc, ref))

    # Fine L1/L2 grid for EN-LogLogAFT (t-0 & t-50)
    best_ll = (ref.mean(), "l1=0.05,l2=1.0", p_ll0)
    for l1, l2 in [(0.03, 1.5), (0.04, 1.8), (0.04, 2.5), (0.06, 1.5), (0.06, 2.2), (0.03, 3.0)]:
        sc, ps = ev("ll", X_ti, t, lambda fi, l1=l1, l2=l2: ElasticNetLogLogisticAFT(l1=l1, l2=l2))
        print(summarize_scores(f"LL (l1={l1:.2f}, l2={l2:.1f})", sc, ref))
        if sc.mean() > best_ll[0]:
            best_ll = (sc.mean(), f"l1={l1},l2={l2}", ps)

    # Fine L1/L2 grid for EN-LogNormAFT
    best_ln = (-1, "", None)
    for l1, l2 in [(0.03, 1.5), (0.04, 1.8), (0.05, 1.0), (0.05, 2.0), (0.06, 1.2)]:
        sc, ps = ev("ln", X_ti, t, lambda fi, l1=l1, l2=l2: ElasticNetLogNormalAFT(l1=l1, l2=l2))
        print(summarize_scores(f"LN (l1={l1:.2f}, l2={l2:.1f})", sc, ref))
        if sc.mean() > best_ln[0]:
            best_ln = (sc.mean(), f"l1={l1},l2={l2}", ps)

    # Also test FULL 246f registry features with EN-LogLogAFT (for ST2!)
    s_ll_full, p_ll_full = ev("ll_full", X_full, t, lambda fi: ElasticNetLogLogisticAFT(l1=0.05, l2=1.5))
    print(summarize_scores("LL FULL-246f (ST2 ref)", s_ll_full, ref))

    print("\n=== 2. GBDT LogLogAFT & GBDT LogNormAFT (3 seeds each) ===")
    s_gbll3, p_gbll3 = ev("gbll3", X_ti, t, lambda fi: GradientBoostedLogLogisticAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=30, subsample=0.75, colsample=0.32, scale=0.85, seed=42+fi))
    print(summarize_scores("GBDT LogLog d=3 (1s)", s_gbll3, ref))
    s_gbll4, p_gbll4 = ev("gbll4", X_ti, t, lambda fi: GradientBoostedLogLogisticAFT(n_estimators=200, learning_rate=0.025, max_depth=4, min_samples_leaf=35, subsample=0.75, colsample=0.28, scale=0.85, seed=142+fi))
    print(summarize_scores("GBDT LogLog d=4 (1s)", s_gbll4, ref))
    s_gbln3, p_gbln3 = ev("gbln3", X_ti, t, lambda fi: GradientBoostedLogNormalAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=30, subsample=0.75, colsample=0.32, scale=0.95, seed=242+fi))
    print(summarize_scores("GBDT LogNorm d=3 (1s)", s_gbln3, ref))
    s_gbln2, p_gbln2 = ev("gbln2", X_ti, t, lambda fi: GradientBoostedLogNormalAFT(n_estimators=220, learning_rate=0.025, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.38, scale=0.95, seed=342+fi))
    print(summarize_scores("GBDT LogNorm d=2 (1s)", s_gbln2, ref))

    # Bagged 3-seed versions for the ensemble!
    p_ll_b, p_ln_b = [], []
    for fi, (tr_idx, va_idx) in enumerate(splits):
        p_ll_b.append(np.mean([
            GradientBoostedLogLogisticAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=30, subsample=0.75, colsample=0.32, scale=0.85, seed=42+fi+1000*s)
            .fit(X_ti[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_ti[va_idx]) for s in range(3)
        ], axis=0))
        p_ln_b.append(np.mean([
            GradientBoostedLogNormalAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=30, subsample=0.75, colsample=0.32, scale=0.95, seed=542+fi+1000*s)
            .fit(X_ti[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_ti[va_idx]) for s in range(3)
        ], axis=0))

    s_llb = np.array([concordance_index(t[va], p_ll_b[fi], e[va]) for fi, (_, va) in enumerate(splits)])
    s_lnb = np.array([concordance_index(t[va], p_ln_b[fi], e[va]) for fi, (_, va) in enumerate(splits)])
    print(summarize_scores("GBDT LogLog d=3 (3s bag!)", s_llb, ref))
    print(summarize_scores("GBDT LogNorm d=3 (3s bag!)", s_lnb, ref))

    print(f"\nBest LL: {best_ll[1]} -> {best_ll[0]:.5f} | Best LN: {best_ln[1]} -> {best_ln[0]:.5f}")

    # Test Probit-Rank Ultimate AFT Ensemble!
    def ens(label, plist, weights, probit=True):
        w = np.asarray(weights) / np.sum(weights)
        fn = probit_rank if probit else (lambda a: rankdata(a) / len(a))
        sc = np.zeros(n)
        for fi, (_, va_idx) in enumerate(splits):
            b = sum(wi * fn(p[fi]) for wi, p in zip(w, plist))
            sc[fi] = concordance_index(t[va_idx], b, e[va_idx])
        print(summarize_scores(label, sc, ref))

    print("\n=== 3. FINAL V5 PURE NON-PH AFT PROBIT-RANK ENSEMBLES ===")
    ens("V5_AFT_EQ (4 models, PROBIT)", [best_ll[2], best_ln[2], p_ll_b, p_ln_b], [1, 1, 1, 1], True)
    ens("V5_AFT_55_45 (Lin/Tree, PROBIT)", [best_ll[2], best_ln[2], p_ll_b, p_ln_b], [0.30, 0.25, 0.25, 0.20], True)
    ens("V5_AFT_50_50 (Lin/Tree, PROBIT)", [best_ll[2], best_ln[2], p_ll_b, p_ln_b], [0.25, 0.25, 0.25, 0.25], True)
    ens("V5_AFT_60_40 (Lin/Tree, UNIF)", [best_ll[2], best_ln[2], p_ll_b, p_ln_b], [0.30, 0.30, 0.20, 0.20], False)


if __name__ == "__main__":
    main()
