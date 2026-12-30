from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, RidgeCox, make_cv_splits, summarize_scores
from hunt_v2_features import build_v2_features
from run_models_and_ensemble import ElasticNetCox, GradientBoostedCox, WeibullAFT, MartingaleExtraTrees, _breslow_grad
from tune_v3 import SmoothRankCox


def compute_ipcw_km(times, events):
    """Kaplan-Meier estimate of censoring distribution G(t) = P(C > t) for IPCW weights."""
    order = np.argsort(times, kind="mergesort")
    t_s = times[order]
    c_s = 1 - events[order]  # 1 = censored
    uniq_t = np.unique(t_s)
    g_vals = []
    surv = 1.0
    n = len(t_s)
    for ut in uniq_t:
        at_risk = np.sum(t_s >= ut)
        d_c = np.sum((t_s == ut) & (c_s == 1))
        if at_risk > 0:
            surv *= (1.0 - d_c / at_risk)
        g_vals.append(max(surv, 0.05))
    return uniq_t, np.asarray(g_vals)


def get_g_prob(uniq_t, g_vals, query_t):
    idx = np.searchsorted(uniq_t, query_t, side="left") - 1
    out = np.ones(len(query_t), dtype=np.float64)
    ok = idx >= 0
    out[ok] = g_vals[idx[ok]]
    return out


class MultiHorizonIPCW:
    """IPCW-weighted multi-horizon progression probability model (Logit or HGB)."""
    def __init__(self, horizons=(270, 450, 700, 1000, 1300), kind="logit", C=0.05, seed=42):
        self.horizons = horizons
        self.kind = kind
        self.C = C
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
        X_use = Xs if self.kind == "logit" else X[:, self.keep_]

        uniq_t, g_vals = compute_ipcw_km(times, events)
        self.models_ = []
        for h in self.horizons:
            # Binary label: 1 if event occurred by h; 0 if still alive/at risk past h
            known = ((events == 1) & (times <= h)) | (times > h)
            if known.sum() < 40:
                continue
            yk = ((events[known] == 1) & (times[known] <= h)).astype(np.int64)
            if yk.sum() < 10 or (len(yk) - yk.sum()) < 10:
                continue
            # IPCW weights: events weighted by 1/G(t_i), survivors past h weighted by 1/G(h)
            tk = np.where(yk == 1, times[known], h)
            wk = 1.0 / get_g_prob(uniq_t, g_vals, tk)
            wk = np.clip(wk, 0.2, 10.0)
            wk = wk / wk.mean()
            if self.kind == "logit":
                m = LogisticRegression(C=self.C, max_iter=400)
                m.fit(X_use[known], yk, sample_weight=wk)
            else:
                m = HistGradientBoostingClassifier(
                    max_depth=2, learning_rate=0.03, max_iter=110,
                    min_samples_leaf=30, l2_regularization=10.0, random_state=self.seed + int(h)
                )
                m.fit(X_use[known], yk, sample_weight=wk)
            self.models_.append((h, m))
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        if self.kind == "logit":
            X_use = np.clip(self.sc_.transform(self.imp_.transform(X))[:, self.nz_], -5.0, 5.0)
        else:
            X_use = X
        if not self.models_:
            return np.zeros(len(X))
        risks = [m.predict_proba(X_use)[:, 1] for _, m in self.models_]
        return np.mean(risks, axis=0)


class HistGBDT_Martingale:
    """Native-NaN HistGradientBoostingRegressor on exact Cox null-model martingale residuals (multi-seed)."""
    def __init__(self, max_depth=2, lr=0.025, max_iter=140, min_leaf=30, l2=15.0, seeds=(42, 142, 242)):
        self.max_depth = max_depth
        self.lr = lr
        self.max_iter = max_iter
        self.min_leaf = min_leaf
        self.l2 = l2
        self.seeds = seeds

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        order = np.argsort(times, kind="mergesort")
        m_res = _breslow_grad(np.zeros(len(times)), times[order], events[order])
        y = np.empty_like(m_res)
        y[order] = m_res
        self.models_ = []
        for s in self.seeds:
            m = HistGradientBoostingRegressor(
                max_depth=self.max_depth, learning_rate=self.lr, max_iter=self.max_iter,
                min_samples_leaf=self.min_leaf, l2_regularization=self.l2,
                max_features=0.5, random_state=s
            )
            m.fit(X[:, self.keep_], y)
            self.models_.append(m)
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        return np.mean([m.predict(X) for m in self.models_], axis=0)


def build_v4_features(main_df, sides):
    """V2 + late-vs-early window changes (Day >= 45 vs Day <= 7) incl. Fridericia QTcF recovery!"""
    v2, g = build_v2_features(main_df, sides)
    ids = main_df["USUBJID"].values
    add = pd.DataFrame(index=v2.index)

    # Windowed ECG with Fridericia recovery (QTCF_REC late-early, late_only!)
    ecg = sides.get("ECG", pd.DataFrame())
    if len(ecg) > 0 and "USUBJID" in ecg.columns:
        ed = ecg[ecg["USUBJID"].isin(ids)].copy()
        ed["ECGDAY"] = pd.to_numeric(ed["ECGDAY"], errors="coerce")
        for c in ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]:
            ed[c] = pd.to_numeric(ed[c], errors="coerce") if c in ed.columns else np.nan
        rr_est = 60000.0 / ed["EGHEARTRAT"].replace(0.0, np.nan)
        ed["RR_REC"] = ed["RRINTERV"].fillna(rr_est)
        qtcf_est = ed["QTINTERV"] / np.power(np.clip(ed["RR_REC"] / 1000.0, 0.2, 3.0), 1.0 / 3.0)
        ed["QTCF_REC"] = ed["QTCFTIME"].fillna(qtcf_est)
        early = ed[ed["ECGDAY"] <= 7].sort_values(["USUBJID", "ECGDAY"]).groupby("USUBJID")
        late = ed[ed["ECGDAY"] >= 45].sort_values(["USUBJID", "ECGDAY"]).groupby("USUBJID")
        for c in ["QTCF_REC", "QTINTERV", "RR_REC", "EGHEARTRAT"]:
            ev0 = early[c].first().reindex(ids).values
            lv1 = late[c].last().reindex(ids).values
            add[f"w_ecg_{c}_late"] = lv1
            add[f"w_ecg_{c}_le_delta"] = lv1 - ev0

    # Windowed VS, ECOG, QS
    for tbl, dcol, cols in [
        ("VS", "VSTESTDAY", ["SYSBP", "WEIGHT", "HRTRATE"]),
        ("ECOG", "ECOGDAY", ["ECOG"]),
        ("QS1", "QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
        ("QS2", "QSDAY", ["SCORE4", "SCORE5"]),
    ]:
        df = sides.get(tbl, pd.DataFrame())
        if len(df) > 0 and "USUBJID" in df.columns:
            dd = df[df["USUBJID"].isin(ids)].copy()
            dd[dcol] = pd.to_numeric(dd[dcol], errors="coerce")
            early = dd[dd[dcol] <= 7].sort_values(["USUBJID", dcol]).groupby("USUBJID")
            late = dd[dd[dcol] >= 45].sort_values(["USUBJID", dcol]).groupby("USUBJID")
            for c in cols:
                dd[c] = pd.to_numeric(dd[c], errors="coerce") if c in dd.columns else np.nan
                ev0 = early[c].first().reindex(ids).values
                lv1 = late[c].last().reindex(ids).values
                add[f"w_{tbl}_{c}_late"] = lv1
                add[f"w_{tbl}_{c}_le_delta"] = lv1 - ev0

    # Also test strong clinical cross-feature interactions & comorbidity clusters
    # (liver met + recent prior tx + grade + receptor)
    add["metaloc4_x_grade"] = v2["METALOC4"].fillna(0) * v2["HISTGRAD"].fillna(2)
    add["metaloc4_x_rec2_neg"] = v2["METALOC4"].fillna(0) * (1.0 - v2["RECSTATUS2"].fillna(1))
    add["metaloc4_x_ecog_max"] = v2["METALOC4"].fillna(0) * v2["ecog_ECOG_max"].fillna(0)
    add["metaloc4_x_pm_lines"] = v2["METALOC4"].fillna(0) * v2["pm_n_lines"].fillna(0)
    add["ecog_max_x_age12"] = v2["ecog_ECOG_max"].fillna(0) * v2["age_is_1_2"].fillna(0)

    # Prior treatment intensity composite
    add["prior_lines_plus_rad_sur"] = v2["pm_n_lines"].fillna(0) + v2["pr_n"].fillna(0) + v2["ps_n"].fillna(0)
    add["cm_plus_mh_log"] = np.log1p(np.expm1(v2["log_CMCOUNT"].fillna(0)) + np.expm1(v2["log_MHCOUNT"].fillna(0)))

    # Specific top-prevalence CMATC/MHSOC/SAESOC group counts (safe!)
    soc = g["safety_soc"]
    for pref in ["SAESOC_", "CTCSOC_", "MHSOC_", "CMATC_"]:
        cs = [c for c in soc.columns if c.startswith(pref)]
        if cs:
            add[f"n_active_{pref.rstrip('_')}"] = soc[cs].fillna(0).sum(axis=1).values

    # Check if QS late vs early composite helps
    out = pd.concat([v2, add], axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out, g


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    v2, g = build_v2_features(tr, sides)
    v4, _ = build_v4_features(tr, sides)
    v4_soc = pd.concat([v4, g["safety_soc"]], axis=1)
    v4_soc = v4_soc.loc[:, ~v4_soc.columns.duplicated()]
    print(f"V2={v2.shape}, V4={v4.shape}, V4+SOC={v4_soc.shape}")

    X_v2 = v2.values.astype(np.float64)
    X_v4 = v4.values.astype(np.float64)
    X_v4s = v4_soc.values.astype(np.float64)
    n = len(splits)

    # Reference: V3 ElasticNet V2 (0.64008)
    ref = np.zeros(n)
    p_en2 = []
    for fi, (tr_idx, va_idx) in enumerate(splits):
        p = ElasticNetCox(l1=0.08, l2=0.3).fit(X_v2[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v2[va_idx])
        p_en2.append(p)
        ref[fi] = concordance_index(t[va_idx], p, e[va_idx])

    print("\n=== V4 BREAKTHROUGH LAB (10x5 = 50 folds) ===")
    print(summarize_scores("REF V2 ENet (l1=.08)", ref))

    preds = {"en2": p_en2}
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
        preds[name] = ps
        print(summarize_scores(name, sc, ref))
        return sc

    ev("V4 ENet (l1=.08, l2=.3)", X_v4, lambda fi: ElasticNetCox(l1=0.08, l2=0.3))
    ev("V4 ENet (l1=.10, l2=.5)", X_v4, lambda fi: ElasticNetCox(l1=0.10, l2=0.5))
    ev("V4 RankCox (l1=.08, l2=.4)", X_v4, lambda fi: SmoothRankCox(l1=0.08, l2=0.4, temp=0.5, max_pairs=7000, seed=42 + fi))
    ev("V4 MultiH IPCW Logit (C=.02)", X_v4, lambda fi: MultiHorizonIPCW(kind="logit", C=0.02))
    ev("V4 MultiH IPCW HGB (d=2)", X_v4, lambda fi: MultiHorizonIPCW(kind="hgb", seed=42 + fi))
    ev("V4+SOC MultiH IPCW HGB (d=2)", X_v4s, lambda fi: MultiHorizonIPCW(kind="hgb", seed=142 + fi), rare=20)
    ev("V4 HistGBDT Mart (3s, d=2)", X_v4, lambda fi: HistGBDT_Martingale(max_depth=2, lr=0.025, max_iter=150, min_leaf=30, l2=15.0, seeds=(42+fi, 142+fi, 242+fi)))
    ev("V4+SOC HistGBDT Mart (3s, d=2)", X_v4s, lambda fi: HistGBDT_Martingale(max_depth=2, lr=0.025, max_iter=150, min_leaf=30, l2=15.0, seeds=(42+fi, 142+fi, 242+fi)), rare=20)
    ev("V4 GBDT Cox (2s, d=2)", X_v4, lambda fi: GradientBoostedCox(n_estimators=150, learning_rate=0.025, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.35, seed=42 + fi))
    ev("V4+SOC GBDT Cox (d=2)", X_v4s, lambda fi: GradientBoostedCox(n_estimators=150, learning_rate=0.025, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.35, seed=142 + fi), rare=20)
    ev("V4 WeibullAFT (l2=2.5)", X_v4, lambda fi: WeibullAFT(l2=2.5))

    print("\n=== V4 SUPER-ENSEMBLES ===")
    def ens(label, keys, weights=None):
        if weights is None:
            weights = np.ones(len(keys)) / len(keys)
        weights = np.asarray(weights) / np.sum(weights)
        sc = np.zeros(n)
        for fi, (_, va_idx) in enumerate(splits):
            b = sum(w * (rankdata(preds[k][fi]) / len(va_idx)) for w, k in zip(weights, keys))
            sc[fi] = concordance_index(t[va_idx], b, e[va_idx])
        print(summarize_scores(label, sc, ref))

    ens("V4_ENS_A (all diverse eq)", [
        "V4 ENet (l1=.08, l2=.3)", "V4 RankCox (l1=.08, l2=.4)",
        "V4 MultiH IPCW Logit (C=.02)", "V4+SOC MultiH IPCW HGB (d=2)",
        "V4+SOC HistGBDT Mart (3s, d=2)", "V4+SOC GBDT Cox (d=2)", "V4 WeibullAFT (l2=2.5)"
    ])
    ens("V4_ENS_B (best lin+HGB+IPCW)", [
        "V4 ENet (l1=.08, l2=.3)", "V4 RankCox (l1=.08, l2=.4)",
        "V4 MultiH IPCW Logit (C=.02)", "V4+SOC MultiH IPCW HGB (d=2)",
        "V4+SOC HistGBDT Mart (3s, d=2)", "V4+SOC GBDT Cox (d=2)"
    ], [0.22, 0.18, 0.10, 0.18, 0.18, 0.14])
    ens("V4_ENS_C (V2 ENet + V4 all)", [
        "en2", "V4 ENet (l1=.08, l2=.3)", "V4 RankCox (l1=.08, l2=.4)",
        "V4+SOC MultiH IPCW HGB (d=2)", "V4+SOC HistGBDT Mart (3s, d=2)", "V4+SOC GBDT Cox (d=2)"
    ], [0.15, 0.15, 0.15, 0.20, 0.20, 0.15])
    ens("V4_ENS_D (HGB+IPCW pure native)", [
        "V4+SOC MultiH IPCW HGB (d=2)", "V4+SOC HistGBDT Mart (3s, d=2)"
    ])


if __name__ == "__main__":
    main()
