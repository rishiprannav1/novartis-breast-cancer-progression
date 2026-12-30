from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import (
    load_raw_data, concordance_index, RidgeCox,
    breslow_cox_neg_log_lik_and_grad,
    make_cv_splits, summarize_scores
)
from surgical_features import build_curated_features


def _prep(X_tr, X_va, clip_z=5.0, scale=True):
    keep = ~np.isnan(X_tr).all(axis=0)
    X_tr = X_tr[:, keep]
    X_va = X_va[:, keep]
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(X_tr)
    X_va = imp.transform(X_va)
    if scale:
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_va = sc.transform(X_va)
        nz = sc.scale_ > 1e-8
        X_tr = np.clip(X_tr[:, nz], -clip_z, clip_z)
        X_va = np.clip(X_va[:, nz], -clip_z, clip_z)
    return X_tr, X_va


def _breslow_grad(eta, times, events):
    """Exact negative gradient of Breslow Cox partial log-likelihood w.r.t. eta (pseudo-residuals).
    Assumes rows are sorted ascending by times."""
    eta = np.clip(eta, -15.0, 15.0)
    exp_eta = np.exp(eta)
    cum_exp = np.cumsum(exp_eta[::-1])[::-1]

    n = len(times)
    first_idx = np.empty(n, dtype=np.int64)
    first_idx[0] = 0
    for i in range(1, n):
        first_idx[i] = first_idx[i - 1] if times[i] == times[i - 1] else i

    s0 = cum_exp[first_idx]
    ev = events.astype(np.float64)
    # Cumulative hazard contribution H_i = sum_{j: t_j <= t_i} d_j / S0_j
    d_over_s0 = np.zeros(n, dtype=np.float64)
    # Aggregate event counts per unique time index
    np.add.at(d_over_s0, first_idx, ev)
    # Only evaluate at unique first_idx positions
    uniq_mask = np.zeros(n, dtype=bool)
    uniq_mask[first_idx] = True
    h_inc = np.zeros(n, dtype=np.float64)
    h_inc[uniq_mask] = d_over_s0[uniq_mask] / np.maximum(s0[uniq_mask], 1e-30)
    cum_h = np.cumsum(h_inc)
    # Martingale residual r_i = e_i - exp(eta_i) * H_0(t_i)
    return ev - exp_eta * cum_h


class ElasticNetCox:
    """Smooth Elastic-Net (Charbonnier L1 + L2) Breslow Cox via L-BFGS."""
    def __init__(self, l1=0.02, l2=0.3, eps=1e-4, max_iter=250):
        self.l1 = l1
        self.l2 = l2
        self.eps = eps
        self.max_iter = max_iter

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        times = np.asarray(times, dtype=np.float64)
        events = np.asarray(events, dtype=np.int64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])
        self.sc_ = StandardScaler()
        Xs = self.sc_.fit_transform(Xi)
        self.nz_ = self.sc_.scale_ > 1e-8
        Xs = np.clip(Xs[:, self.nz_], -5.0, 5.0)

        order = np.argsort(times, kind="mergesort")
        Xo, to, eo = Xs[order], times[order], events[order]
        p = Xo.shape[1]

        def obj(beta):
            nll, grad = breslow_cox_neg_log_lik_and_grad(beta, Xo, to, eo, l2=self.l2)
            sq = np.sqrt(beta * beta + self.eps)
            nll += self.l1 * np.sum(sq)
            grad += self.l1 * (beta / sq)
            return nll, grad

        res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.beta_ = res.x
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xi = self.imp_.transform(X)
        Xs = np.clip(self.sc_.transform(Xi)[:, self.nz_], -5.0, 5.0)
        return Xs @ self.beta_


class GradientBoostedCox:
    """Exact vectorised Gradient-Boosted Breslow Cox Proportional Hazards trees."""
    def __init__(self, n_estimators=90, learning_rate=0.04, max_depth=2, min_samples_leaf=20,
                 subsample=0.8, colsample=0.6, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.colsample = colsample
        self.seed = seed

    def fit(self, X, times, events):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])

        order = np.argsort(times, kind="mergesort")
        Xo = Xi[order]
        to = np.asarray(times, dtype=np.float64)[order]
        eo = np.asarray(events, dtype=np.int64)[order]

        n, p = Xo.shape
        eta = np.zeros(n, dtype=np.float64)
        self.trees_ = []
        self.cols_ = []

        for _ in range(self.n_estimators):
            grad = _breslow_grad(eta, to, eo)
            row_idx = rng.choice(n, size=max(10, int(self.subsample * n)), replace=False)
            col_idx = rng.choice(p, size=max(1, int(self.colsample * p)), replace=False)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 1_000_000)),
            )
            tree.fit(Xo[row_idx][:, col_idx], grad[row_idx])
            pred = tree.predict(Xo[:, col_idx])
            # Center update for numerical stability
            pred -= pred.mean()
            eta += self.learning_rate * pred
            self.trees_.append(tree)
            self.cols_.append(col_idx)
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xi = self.imp_.transform(X)
        out = np.zeros(len(Xi), dtype=np.float64)
        for tree, col_idx in zip(self.trees_, self.cols_):
            out += self.learning_rate * tree.predict(Xi[:, col_idx])
        return out


class WeibullAFT:
    """Exact L2-penalised parametric Weibull Accelerated Failure Time model.
    Returns negative predicted log-time so higher = higher risk."""
    def __init__(self, l2=0.5, max_iter=250):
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
        n, p = Xs.shape
        n_ev = max(e.sum(), 1.0)

        def obj(params):
            intercept = params[0]
            log_sigma = np.clip(params[1], -2.0, 2.0)
            beta = params[2:]
            sigma = np.exp(log_sigma)
            mu = intercept + Xs @ beta
            z = np.clip((log_t - mu) / sigma, -15.0, 15.0)
            ez = np.exp(z)
            nll = -np.sum(e * (z - log_sigma) - ez) / n_ev + 0.5 * self.l2 * np.dot(beta, beta)
            d_nll_dz = -(e - ez) / n_ev
            d_mu = -d_nll_dz / sigma
            d_inter = np.sum(d_mu)
            d_beta = Xs.T @ d_mu + self.l2 * beta
            d_lsig = np.sum(e / n_ev - d_nll_dz * z)
            return nll, np.concatenate(([d_inter, d_lsig], d_beta))

        init = np.zeros(p + 2)
        init[0] = np.median(log_t)
        res = minimize(obj, init, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.intercept_ = res.x[0]
        self.beta_ = res.x[2:]
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xi = self.imp_.transform(X)
        Xs = np.clip(self.sc_.transform(Xi)[:, self.nz_], -5.0, 5.0)
        # Negate predicted log-time => higher value = shorter survival = higher risk
        return -(self.intercept_ + Xs @ self.beta_)


class DiscreteTimeHazard:
    """Pooled person-period discrete-time hazard model (Logistic or HGB)."""
    def __init__(self, bins=(100, 200, 350, 550, 800, 1150, 1600, 2600), model="logit", C=0.05):
        self.bins = np.asarray(bins, dtype=np.float64)
        self.model = model
        self.C = C

    def _expand(self, X, times, events):
        Xs, ys, bs = [], [], []
        n_bins = len(self.bins) - 1
        for i in range(len(times)):
            ti, ei = times[i], events[i]
            for b in range(n_bins):
                lo, hi = self.bins[b], self.bins[b + 1]
                if ti >= lo:
                    Xs.append(X[i])
                    ys.append(1 if (ei == 1 and ti < hi) else 0)
                    bs.append(b)
                if ti < hi:
                    break
        Xs = np.asarray(Xs, dtype=np.float64)
        bs = np.asarray(bs, dtype=np.int64)
        ys = np.asarray(ys, dtype=np.int64)
        oh = np.eye(n_bins, dtype=np.float64)[bs]
        return np.hstack([Xs, oh]), ys

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])
        self.sc_ = StandardScaler()
        Xs = self.sc_.fit_transform(Xi)
        self.nz_ = self.sc_.scale_ > 1e-8
        Xs = np.clip(Xs[:, self.nz_], -5.0, 5.0)
        Xe, ye = self._expand(Xs, times, events)
        if self.model == "logit":
            self.clf_ = LogisticRegression(C=self.C, max_iter=500, solver="lbfgs")
        else:
            self.clf_ = HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.03, max_iter=100,
                min_samples_leaf=40, l2_regularization=5.0, random_state=42
            )
        self.clf_.fit(Xe, ye)
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xi = self.imp_.transform(X)
        Xs = np.clip(self.sc_.transform(Xi)[:, self.nz_], -5.0, 5.0)
        n_bins = len(self.bins) - 1
        # Average predicted hazard logit across all intervals
        risk = np.zeros(len(Xs), dtype=np.float64)
        for b in range(n_bins):
            oh = np.zeros((len(Xs), n_bins), dtype=np.float64)
            oh[:, b] = 1.0
            p = np.clip(self.clf_.predict_proba(np.hstack([Xs, oh]))[:, 1], 1e-6, 1 - 1e-6)
            risk += np.log(p / (1.0 - p)) / n_bins
        return risk


class MartingaleExtraTrees:
    """ExtraTrees regressor on exact Cox null-model martingale residuals (bagged survival forest proxy)."""
    def __init__(self, n_estimators=400, max_depth=6, min_samples_leaf=15, seed=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])

        order = np.argsort(times, kind="mergesort")
        m_res = _breslow_grad(np.zeros(len(times)), times[order], events[order])
        # Unsort back
        y_mart = np.empty_like(m_res)
        y_mart[order] = m_res

        self.reg_ = ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=0.4,
            random_state=self.seed,
            n_jobs=-1,
        )
        self.reg_.fit(Xi, y_mart)
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xi = self.imp_.transform(X)
        return self.reg_.predict(Xi)


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    cur, g = build_curated_features(tr, sides)
    bc_cols = [c for c in cur.columns if c in g["base_clinical"].columns or c in ("liver_x_n_sites","bone_only","er_pr_both_pos")]
    pt_cols = [c for c in cur.columns if c.startswith(("pm_","pr_","ps_","dfi_","prior_","log_days_since_any","tfi_"))]
    ec_cols = [c for c in cur.columns if c.startswith("ecog_")]
    vs_cols = [c for c in cur.columns if c.startswith("vs_")]
    qs_cols = [c for c in cur.columns if c.startswith("qs_")]
    ecg_cols = [c for c in cur.columns if c.startswith("ecg_")]
    sb_cols = [c for c in cur.columns if c in ("ae_rib_1","ae_rib_2","ae_rib_any","log_SAECOUNT","log_CTCCOUNT","log_MHCOUNT","log_CMCOUNT","has_sae","has_ctc","log_total_ae_cnt")]

    # Feature views
    X_base = g["base_clinical"].values.astype(np.float64)
    X_core = cur[bc_cols + pt_cols + ec_cols + sb_cols].values.astype(np.float64)  # J
    X_core_qs = cur[bc_cols + pt_cols + ec_cols + qs_cols + sb_cols].values.astype(np.float64)
    X_full = cur.values.astype(np.float64)  # G (all 123 curated shift-safe cols)
    # Full + active SOC/CMATC (only for sparse ElasticNet & GBDT!)
    soc_df = g["safety_soc"]
    X_full_soc = pd.concat([cur, soc_df], axis=1).values.astype(np.float64)

    n_folds = len(splits)
    n_rows = len(tr)
    oof_preds = {}
    scores = {}

    def run_model(name, X_mat, factory, filter_rare=0):
        sc = np.zeros(n_folds)
        # Store per-fold normalized predictions for ensemble evaluation
        fold_preds = []
        for fi, (tr_idx, va_idx) in enumerate(splits):
            Xtr, Xva = X_mat[tr_idx], X_mat[va_idx]
            if filter_rare > 0:
                keep = np.nansum(Xtr != 0, axis=0) >= filter_rare
                Xtr, Xva = Xtr[:, keep], Xva[:, keep]
            m = factory(fi).fit(Xtr, t[tr_idx], e[tr_idx])
            p = m.predict_risk(Xva)
            p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
            fold_preds.append(p)
            sc[fi] = concordance_index(t[va_idx], p, e[va_idx])
        scores[name] = sc
        oof_preds[name] = fold_preds
        return sc

    # Reference baseline
    ref = run_model("0_BASE_RidgeCox", X_base, lambda fi: RidgeCox(l2=0.05))
    print("=== PHASE 5: DIVERSE SURVIVAL MODELS (10x5 = 50 folds) ===")
    print(summarize_scores("0_BASE_RidgeCox (28f)", ref))

    # 1. RidgeCox (Linear PH)
    s1 = run_model("1_RidgeCox_Core", X_core, lambda fi: RidgeCox(l2=0.5))
    print(summarize_scores("1_RidgeCox_Core (J)", s1, ref))

    s1b = run_model("1b_RidgeCox_CoreQS", X_core_qs, lambda fi: RidgeCox(l2=0.7))
    print(summarize_scores("1b_RidgeCox_CoreQS", s1b, ref))

    s1c = run_model("1c_RidgeCox_Full", X_full, lambda fi: RidgeCox(l2=1.5))
    print(summarize_scores("1c_RidgeCox_Full (G,123f)", s1c, ref))

    # 2. ElasticNet Cox (Sparse L1+L2 PH)
    s2a = run_model("2a_ElasticNetCox_Full", X_full, lambda fi: ElasticNetCox(l1=0.03, l2=0.5))
    print(summarize_scores("2a_ElasticNetCox_Full", s2a, ref))

    s2b = run_model("2b_ElasticNetCox_FullSOC", X_full_soc, lambda fi: ElasticNetCox(l1=0.04, l2=0.5), filter_rare=20)
    print(summarize_scores("2b_ElasticNetCox_Full+SOC", s2b, ref))

    # 3. Gradient-Boosted Cox Trees (Nonlinear PH)
    s3a = run_model("3a_GBDTCox_CoreQS", X_core_qs, lambda fi: GradientBoostedCox(
        n_estimators=100, learning_rate=0.035, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.6, seed=42 + fi
    ))
    print(summarize_scores("3a_GBDTCox_CoreQS (d=2)", s3a, ref))

    s3b = run_model("3b_GBDTCox_Full", X_full, lambda fi: GradientBoostedCox(
        n_estimators=120, learning_rate=0.03, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.45, seed=142 + fi
    ))
    print(summarize_scores("3b_GBDTCox_Full (d=2)", s3b, ref))

    s3c = run_model("3c_GBDTCox_FullSOC", X_full_soc, lambda fi: GradientBoostedCox(
        n_estimators=120, learning_rate=0.03, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.4, seed=242 + fi
    ), filter_rare=20)
    print(summarize_scores("3c_GBDTCox_Full+SOC (d=2)", s3c, ref))

    # 4. Weibull AFT (Parametric Accelerated Failure Time)
    s4 = run_model("4_WeibullAFT_CoreQS", X_core_qs, lambda fi: WeibullAFT(l2=0.7))
    print(summarize_scores("4_WeibullAFT_CoreQS", s4, ref))

    s4b = run_model("4b_WeibullAFT_Full", X_full, lambda fi: WeibullAFT(l2=1.5))
    print(summarize_scores("4b_WeibullAFT_Full", s4b, ref))

    # 5. Discrete-Time Hazard (Logistic + HGB)
    s5a = run_model("5a_DiscTime_Logit_CoreQS", X_core_qs, lambda fi: DiscreteTimeHazard(model="logit", C=0.02))
    print(summarize_scores("5a_DiscTime_Logit_CoreQS", s5a, ref))

    # 6. Bagged Survival Forest Proxy (ExtraTrees on Cox Martingale Residuals)
    s6a = run_model("6a_MartET_CoreQS", X_core_qs, lambda fi: MartingaleExtraTrees(n_estimators=300, max_depth=6, min_samples_leaf=18, seed=42 + fi))
    print(summarize_scores("6a_MartET_CoreQS", s6a, ref))

    s6b = run_model("6b_MartET_Full", X_full, lambda fi: MartingaleExtraTrees(n_estimators=300, max_depth=6, min_samples_leaf=18, seed=42 + fi))
    print(summarize_scores("6b_MartET_Full", s6b, ref))

    # Phase 6: Rank-averaged diverse ensembles!
    print("\n=== PHASE 6: RANK-AVERAGED ENSEMBLES (within-fold rank normalized) ===")
    def eval_ens(name, model_names, weights=None):
        if weights is None:
            weights = np.ones(len(model_names)) / len(model_names)
        else:
            weights = np.asarray(weights, dtype=np.float64)
            weights = weights / weights.sum()
        sc = np.zeros(n_folds)
        for fi, (_, va_idx) in enumerate(splits):
            blend = np.zeros(len(va_idx), dtype=np.float64)
            for mn, w in zip(model_names, weights):
                r = rankdata(oof_preds[mn][fi]) / len(va_idx)
                blend += w * r
            sc[fi] = concordance_index(t[va_idx], blend, e[va_idx])
        print(summarize_scores(name, sc, ref))
        return sc

    # Compare prediction correlation across families (repeat 0)
    print("\n--- Mean Spearman/rank correlation across model families (first 5 folds) ---")
    rep_models = ["1b_RidgeCox_CoreQS", "2a_ElasticNetCox_Full", "3b_GBDTCox_Full", "4_WeibullAFT_CoreQS", "5a_DiscTime_Logit_CoreQS", "6b_MartET_Full"]
    corr_mat = np.zeros((len(rep_models), len(rep_models)))
    for fi in range(5):
        ranks = np.column_stack([rankdata(oof_preds[m][fi]) for m in rep_models])
        corr_mat += np.corrcoef(ranks.T) / 5.0
    print(pd.DataFrame(corr_mat, index=[m[:12] for m in rep_models], columns=[m[:10] for m in rep_models]).round(3))
    print()

    eval_ens("ENS_A: Ridge+ENet+GBDT (eq)", ["1b_RidgeCox_CoreQS", "2a_ElasticNetCox_Full", "3b_GBDTCox_Full"])
    eval_ens("ENS_B: Ridge+ENet+GBDT+ET (eq)", ["1b_RidgeCox_CoreQS", "2a_ElasticNetCox_Full", "3b_GBDTCox_Full", "6b_MartET_Full"])
    eval_ens("ENS_C: 4-fam+AFT+Disc (eq)", ["1b_RidgeCox_CoreQS", "2a_ElasticNetCox_Full", "3b_GBDTCox_Full", "4_WeibullAFT_CoreQS", "5a_DiscTime_Logit_CoreQS", "6b_MartET_Full"])
    eval_ens("ENS_D: ENetSOC+GBDTSOC+Ridge+ET", ["1b_RidgeCox_CoreQS", "2b_ElasticNetCox_FullSOC", "3c_GBDTCox_FullSOC", "6b_MartET_Full"])
    eval_ens("ENS_E: All Best Diverse (simple)", ["1_RidgeCox_Core", "2a_ElasticNetCox_Full", "2b_ElasticNetCox_FullSOC", "3a_GBDTCox_CoreQS", "3b_GBDTCox_Full", "4_WeibullAFT_CoreQS", "6b_MartET_Full"])
    eval_ens("ENS_F: Linear+GBDT+ET (2:2:1)", ["1_RidgeCox_Core", "2b_ElasticNetCox_FullSOC", "3b_GBDTCox_Full", "3c_GBDTCox_FullSOC", "6b_MartET_Full"], [0.2, 0.2, 0.2, 0.2, 0.2])


if __name__ == "__main__":
    main()
