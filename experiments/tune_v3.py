from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, RidgeCox, make_cv_splits, summarize_scores
from hunt_v2_features import build_v2_features, KernelMartingaleCox
from run_models_and_ensemble import ElasticNetCox, GradientBoostedCox, WeibullAFT, MartingaleExtraTrees, _breslow_grad
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class SmoothRankCox:
    """Directly optimizes smooth pairwise Harrell's C-index surrogate (logistic ranking loss) + Elastic-Net."""
    def __init__(self, l1=0.05, l2=0.5, temp=0.5, max_pairs=6000, max_iter=150, seed=42):
        self.l1 = l1
        self.l2 = l2
        self.temp = temp
        self.max_pairs = max_pairs
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, X, times, events):
        rng = np.random.default_rng(self.seed)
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
        ev_idx = np.where(e == 1)[0]
        # Build difference matrix D = X_i - X_j for permissible pairs (e_i=1, t_i < t_j)
        i_list, j_list = [], []
        n = len(t)
        per_ev = max(5, self.max_pairs // max(len(ev_idx), 1))
        for ei in ev_idx:
            later = np.where(t > t[ei])[0]
            if len(later) == 0:
                continue
            if len(later) > per_ev:
                pick = rng.choice(later, size=per_ev, replace=False)
            else:
                pick = later
            i_list.append(np.full(len(pick), ei, dtype=np.int64))
            j_list.append(pick)
        ii = np.concatenate(i_list)
        jj = np.concatenate(j_list)
        D = Xs[ii] - Xs[jj]
        m_pairs = float(len(D))
        inv_t = 1.0 / self.temp

        def obj(beta):
            z = np.clip((D @ beta) * inv_t, -20.0, 20.0)
            # log(1 + exp(-z))
            loss = np.mean(np.logaddexp(0.0, -z))
            sig_neg = 1.0 / (1.0 + np.exp(z))
            grad = -(D.T @ sig_neg) * (inv_t / m_pairs)
            loss += 0.5 * self.l2 * np.dot(beta, beta)
            grad += self.l2 * beta
            sq = np.sqrt(beta * beta + 1e-4)
            loss += self.l1 * np.sum(sq)
            grad += self.l1 * (beta / sq)
            return loss, grad

        res = minimize(obj, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.beta_ = res.x
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xs = np.clip(self.sc_.transform(self.imp_.transform(X))[:, self.nz_], -5.0, 5.0)
        return Xs @ self.beta_


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    v2, g = build_v2_features(tr, sides)
    # Also add active SOC/HLG + rare filter inside fold
    v2_soc = pd.concat([v2, g["safety_soc"]], axis=1)
    v2_soc = v2_soc.loc[:, ~v2_soc.columns.duplicated()]
    X_v2 = v2.values.astype(np.float64)
    X_v2s = v2_soc.values.astype(np.float64)
    n = len(splits)

    def ev(name, X_mat, fn, rare=0):
        sc = np.zeros(n)
        ps = []
        for fi, (tr_idx, va_idx) in enumerate(splits):
            Xtr, Xva = X_mat[tr_idx], X_mat[va_idx]
            if rare > 0:
                k = np.nansum(Xtr != 0, axis=0) >= rare
                Xtr, Xva = Xtr[:, k], Xva[:, k]
            p = np.nan_to_num(fn(fi).fit(Xtr, t[tr_idx], e[tr_idx]).predict_risk(Xva), nan=0.0)
            ps.append(p)
            sc[fi] = concordance_index(t[va_idx], p, e[va_idx])
        return sc, ps

    print("=== 1. L1 SWEEP ON V2 ELASTIC-NET COX (209f) ===")
    ref, p_ref = ev("V2 ENet l1=0.05", X_v2, lambda fi: ElasticNetCox(l1=0.05, l2=0.5))
    print(summarize_scores("V2 ENet l1=0.05 l2=0.5", ref))
    best_en = (ref.mean(), 0.05, 0.5, p_ref)
    for l1, l2 in [(0.08, 0.3), (0.10, 0.3), (0.12, 0.2), (0.15, 0.1), (0.08, 0.5), (0.12, 0.5), (0.16, 0.5), (0.20, 0.2)]:
        sc, ps = ev(f"l1={l1} l2={l2}", X_v2, lambda fi, l1=l1, l2=l2: ElasticNetCox(l1=l1, l2=l2))
        print(summarize_scores(f"V2 ENet l1={l1:<4} l2={l2:<3}", sc, ref))
        if sc.mean() > best_en[0]:
            best_en = (sc.mean(), l1, l2, ps)

    print("\n=== 2. SMOOTH PAIRWISE C-INDEX RANKING LOSS (DIRECT METRIC!) ===")
    s_rk1, p_rk1 = ev("RankCox l1=.03 l2=.5", X_v2, lambda fi: SmoothRankCox(l1=0.03, l2=0.5, temp=0.5, max_pairs=7000, seed=42 + fi))
    print(summarize_scores("V2 RankCox l1=.03 l2=.5", s_rk1, ref))
    s_rk2, p_rk2 = ev("RankCox l1=.06 l2=.5", X_v2, lambda fi: SmoothRankCox(l1=0.06, l2=0.5, temp=0.5, max_pairs=7000, seed=142 + fi))
    print(summarize_scores("V2 RankCox l1=.06 l2=.5", s_rk2, ref))
    s_rk3, p_rk3 = ev("RankCox l1=.08 l2=.3", X_v2, lambda fi: SmoothRankCox(l1=0.08, l2=0.3, temp=0.4, max_pairs=7000, seed=242 + fi))
    print(summarize_scores("V2 RankCox l1=.08 l2=.3", s_rk3, ref))

    print("\n=== 3. BAGGED V2 GBDT COX (3 seeds) + V2+SOC GBDT COX ===")
    p_gb = []
    s_gb = np.zeros(n)
    p_gbs = []
    s_gbs = np.zeros(n)
    p_et = []
    p_kr = []
    p_aft = []
    for fi, (tr_idx, va_idx) in enumerate(splits):
        # 3-seed bagged GBDT Cox (V2)
        pb = np.mean([
            GradientBoostedCox(n_estimators=140, learning_rate=0.025, max_depth=2,
                               min_samples_leaf=25, subsample=0.75, colsample=0.35, seed=42 + fi + 1000 * s)
            .fit(X_v2[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v2[va_idx])
            for s in range(3)
        ], axis=0)
        p_gb.append(pb)
        s_gb[fi] = concordance_index(t[va_idx], pb, e[va_idx])
        # 3-seed bagged GBDT Cox (V2+SOC)
        k = np.nansum(X_v2s[tr_idx] != 0, axis=0) >= 20
        pbs = np.mean([
            GradientBoostedCox(n_estimators=150, learning_rate=0.025, max_depth=2,
                               min_samples_leaf=25, subsample=0.75, colsample=0.35, seed=542 + fi + 1000 * s)
            .fit(X_v2s[tr_idx][:, k], t[tr_idx], e[tr_idx]).predict_risk(X_v2s[va_idx][:, k])
            for s in range(3)
        ], axis=0)
        p_gbs.append(pbs)
        s_gbs[fi] = concordance_index(t[va_idx], pbs, e[va_idx])
        # ExtraTrees & KernelMart & WeibullAFT
        p_et.append(MartingaleExtraTrees(n_estimators=250, max_depth=6, min_samples_leaf=18, seed=42 + fi).fit(X_v2[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v2[va_idx]))
        p_kr.append(KernelMartingaleCox(alpha=30.0, use_qt=False).fit(X_v2[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v2[va_idx]))
        p_aft.append(WeibullAFT(l2=2.0).fit(X_v2[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v2[va_idx]))

    print(summarize_scores("V2 Bagged GBDT Cox (3s)", s_gb, ref))
    print(summarize_scores("V2+SOC Bagged GBDT (3s)", s_gbs, ref))

    print("\n=== 4. V3 GRAND ENSEMBLES (vs V2 ENet 0.64001) ===")
    p_en_best = best_en[3]
    def ens(label, plist, weights=None):
        if weights is None:
            weights = np.ones(len(plist)) / len(plist)
        weights = np.asarray(weights) / np.sum(weights)
        sc = np.zeros(n)
        for fi, (_, va_idx) in enumerate(splits):
            b = sum(w * (rankdata(p[fi]) / len(va_idx)) for w, p in zip(weights, plist))
            sc[fi] = concordance_index(t[va_idx], b, e[va_idx])
        print(summarize_scores(label, sc, ref))

    ens(f"V3_ENS_A: ENet(best)+Rank+GB+GBS", [p_en_best, p_rk2, p_gb, p_gbs])
    ens(f"V3_ENS_B: +ET+KR+AFT (eq 7)", [p_en_best, p_rk2, p_gb, p_gbs, p_et, p_kr, p_aft])
    ens(f"V3_ENS_C: 60%Lin+40%Tree (w)", [p_en_best, p_rk2, p_aft, p_gb, p_gbs, p_et], [0.30, 0.20, 0.10, 0.15, 0.15, 0.10])
    ens(f"V3_ENS_D: ENet+Rank+GB+GBS+ET", [p_en_best, p_rk2, p_gb, p_gbs, p_et])
    print(f"\nBest single ElasticNet config: l1={best_en[1]}, l2={best_en[2]}, mean={best_en[0]:.5f}")


if __name__ == "__main__":
    main()
