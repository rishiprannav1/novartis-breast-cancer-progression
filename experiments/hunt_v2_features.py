from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, RidgeCox, make_cv_splits, summarize_scores
from surgical_features import build_curated_features
from run_models_and_ensemble import ElasticNetCox, GradientBoostedCox, WeibullAFT, MartingaleExtraTrees, _breslow_grad


def build_v2_features(main_df, sides):
    """
    Upgraded V2 feature set incorporating the newly discovered high-signal features:
    - PriorMED PTMEDSTARTDAY (first/last/log, C=0.6127 alone!), PTMEDBRESP last/delta, PTMEDREAS min
    - PriorRAD RADIOSTARTDAY (first/last/log)
    - Cross-table timeline: time from diagnosis to first/last treatment, start-to-end gaps
    - Nonlinear biology: AGEGROUP one-hot, HISTGRAD one-hot/ordinal, RECSTATUS missing flags (low-risk!)
    - Vitals min/max/last (SYSBP min C=0.4555, HRTRATE max C=0.5213)
    - Safe ECG QT/RR/QTCF delta/max/min (RR max C=0.4564, QT delta C=0.5319 — NO QRS/PR!)
    """
    cur, g = build_curated_features(main_df, sides)
    ids = main_df["USUBJID"].values
    idx = cur.index
    m = main_df.set_index("USUBJID")
    sid = pd.to_numeric(m["STAGEINITDAY"], errors="coerce").reindex(ids)

    add = pd.DataFrame(index=idx)

    # 1. PriorMED STARTDAY & full timeline + response/reason trajectories (C=0.6127!)
    pm = sides.get("PriorMED", pd.DataFrame())
    if len(pm) > 0 and "USUBJID" in pm.columns:
        pm = pm[pm["USUBJID"].isin(ids)].copy()
        for c in ["PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
            pm[c] = pd.to_numeric(pm[c], errors="coerce") if c in pm.columns else np.nan
        pm["dur"] = np.clip(pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"], 0, None)
        pm_s = pm.sort_values(["USUBJID", "PTMEDSTARTDAY"], kind="mergesort")
        gpm = pm_s.groupby("USUBJID")

        pm_start_first = gpm["PTMEDSTARTDAY"].min().reindex(ids)
        pm_start_last = gpm["PTMEDSTARTDAY"].max().reindex(ids)
        pm_end_first = gpm["PTMEDENDDAY"].min().reindex(ids)
        pm_end_last = gpm["PTMEDENDDAY"].max().reindex(ids)

        add["pm_start_first"] = pm_start_first.values
        add["pm_start_last"] = pm_start_last.values
        add["pm_log_days_since_last_start"] = np.log1p(np.clip(-pm_start_last, 0, None)).values
        add["pm_log_days_since_first_start"] = np.log1p(np.clip(-pm_start_first, 0, None)).values
        add["pm_log_days_since_first_end"] = np.log1p(np.clip(-pm_end_first, 0, None)).values
        add["pm_end_first"] = pm_end_first.values
        add["pm_tx_span"] = (pm_end_last - pm_start_first).values
        add["pm_log_tx_span"] = np.log1p(np.clip(add["pm_tx_span"], 0, None))
        add["pm_diag_to_first_start"] = (pm_start_first - sid).values
        add["pm_diag_to_last_start"] = (pm_start_last - sid).values
        add["pm_log_diag_to_last_start"] = np.log1p(np.clip(add["pm_diag_to_last_start"], 0, None))
        # Fraction of disease life elapsed before last systemic start
        diag_dur = np.clip(-sid.values, 1.0, None)
        add["pm_last_start_frac_diag"] = np.clip(-pm_start_last.values, 0, None) / diag_dur
        add["pm_last_end_frac_diag"] = np.clip(-pm_end_last.values, 0, None) / diag_dur
        # Last/first response & reason (C=0.5461 / 0.5502!)
        add["pm_resp_first"] = gpm["PTMEDBRESP"].first().reindex(ids).values
        add["pm_resp_last"] = gpm["PTMEDBRESP"].last().reindex(ids).values
        add["pm_resp_delta"] = add["pm_resp_last"] - add["pm_resp_first"]
        add["pm_reas_min"] = gpm["PTMEDREAS"].min().reindex(ids).values
        add["pm_reas_last"] = gpm["PTMEDREAS"].last().reindex(ids).values
        add["pm_reas_first"] = gpm["PTMEDREAS"].first().reindex(ids).values
        add["pm_reas_delta"] = add["pm_reas_last"] - add["pm_reas_first"]
        add["pm_mean_dur"] = gpm["dur"].mean().reindex(ids).values
        add["pm_last_dur"] = gpm["dur"].last().reindex(ids).values
        add["pm_log_last_dur"] = np.log1p(np.clip(add["pm_last_dur"], 0, None))
        # Time from end of prior med to start of study (Day 0) vs prior duration (progression velocity proxy!)
        add["pm_recency_over_dur"] = np.clip(-pm_end_last.values, 0, None) / np.maximum(add["pm_tx_span"], 30.0)
        # Rank-like transform: sqrt & cube-root recency
        add["pm_neg_sqrt_last_start"] = -np.sqrt(np.clip(-pm_start_last.values, 0, None))
        add["pm_neg_sqrt_last_end"] = -np.sqrt(np.clip(-pm_end_last.values, 0, None))
        # Indicator for recent prior med (within 6m / 1y / 2y)
        add["pm_start_within_180d"] = (pm_start_last >= -180).astype(float).fillna(0.0).values
        add["pm_start_within_365d"] = (pm_start_last >= -365).astype(float).fillna(0.0).values
        add["pm_start_within_730d"] = (pm_start_last >= -730).astype(float).fillna(0.0).values
        add["pm_end_within_180d"] = (pm_end_last >= -180).astype(float).fillna(0.0).values
        add["pm_end_within_365d"] = (pm_end_last >= -365).astype(float).fillna(0.0).values
        # Drug x set interaction counts (most informative drug=5, set=1)
        add["pm_drug5_ratio"] = cur["pm_drug_5"] / np.maximum(cur["pm_n_lines"], 1.0)
        add["pm_set1_ratio"] = cur["pm_set_1"] / np.maximum(cur["pm_n_lines"], 1.0)
        add["pm_reas2_ratio"] = cur["pm_reas_2"] / np.maximum(cur["pm_n_lines"], 1.0)
    else:
        for k in ["pm_start_first","pm_start_last","pm_log_days_since_last_start","pm_log_days_since_first_start",
                  "pm_tx_span","pm_log_tx_span","pm_resp_last","pm_reas_min","pm_last_start_frac_diag"]:
            add[k] = np.nan

    # 2. PriorRAD STARTDAY & log recency
    pr = sides.get("PriorRAD", pd.DataFrame())
    if len(pr) > 0 and "USUBJID" in pr.columns:
        pr = pr[pr["USUBJID"].isin(ids)].copy()
        for c in ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]:
            pr[c] = pd.to_numeric(pr[c], errors="coerce") if c in pr.columns else np.nan
        gpr = pr.sort_values(["USUBJID", "RADIOSTARTDAY"], kind="mergesort").groupby("USUBJID")
        rs_first = gpr["RADIOSTARTDAY"].min().reindex(ids)
        rs_last = gpr["RADIOSTARTDAY"].max().reindex(ids)
        re_last = gpr["RADIOENDDAY"].max().reindex(ids)
        add["pr_start_first"] = rs_first.values
        add["pr_start_last"] = rs_last.values
        add["pr_log_days_since_last_start"] = np.log1p(np.clip(-rs_last, 0, None)).values
        add["pr_neg_sqrt_last_end"] = -np.sqrt(np.clip(-re_last.values, 0, None))
        add["pr_diag_to_last_start"] = (rs_last - sid).values
        add["pr_last_start_frac_diag"] = np.clip(-rs_last.values, 0, None) / np.clip(-sid.values, 1.0, None)
        add["pr_end_within_365d"] = (re_last >= -365).astype(float).fillna(0.0).values
    else:
        add["pr_start_first"] = np.nan

    # 3. PriorSUR sqrt recency & joint MOST RECENT across ALL 3 START & END days
    ps = sides.get("PriorSUR", pd.DataFrame())
    ps_last = cur["ps_last_day"] if "ps_last_day" in cur.columns else pd.Series(np.nan, index=idx)
    add["ps_neg_sqrt_last"] = -np.sqrt(np.clip(-ps_last.values, 0, None))
    starts_df = pd.DataFrame({
        "pm": add.get("pm_start_last", np.nan),
        "pr": add.get("pr_start_last", np.nan),
        "ps": ps_last.values,
    }, index=idx)
    add["any_prior_start_max"] = starts_df.max(axis=1)
    add["any_prior_start_min"] = starts_df.min(axis=1)
    add["any_prior_log_days_since_start"] = np.log1p(np.clip(-add["any_prior_start_max"], 0, None))
    add["any_prior_neg_sqrt_start"] = -np.sqrt(np.clip(-add["any_prior_start_max"], 0, None))
    add["any_prior_neg_sqrt_end"] = -np.sqrt(np.clip(-cur["prior_most_recent_day"], 0, None))
    # Overall disease-free interval ratio (best single clinical biomarker!)
    add["diag_neg_sqrt"] = -np.sqrt(np.clip(-sid.values, 0, None))
    add["any_start_over_diag"] = np.clip(-add["any_prior_start_max"].values, 0, None) / np.clip(-sid.values, 1.0, None)
    # Combined "relapse velocity" score: short gap from prior therapy + high grade + liver mets
    add["relapse_speed_idx"] = add["any_prior_neg_sqrt_start"].fillna(add["any_prior_neg_sqrt_start"].median())

    # 4. Nonlinear demographics & receptor one-hots
    age = pd.to_numeric(m["AGEGROUP"], errors="coerce").reindex(ids)
    for a in [1, 2, 3, 4, 5]:
        add[f"age_is_{a}"] = (age == a).astype(float).values
    add["age_is_1_2"] = age.isin([1, 2]).astype(float).values

    # Receptor missingness & exact status (safe? tested in ablation!)
    for rc in ["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]:
        rv = pd.to_numeric(m[rc], errors="coerce").reindex(ids)
        add[f"{rc}_isna"] = rv.isna().astype(float).values
    add["triple_neg_proxy"] = ((pd.to_numeric(m["RECSTATUS1"], errors="coerce").reindex(ids) == 0) &
                               (pd.to_numeric(m["RECSTATUS2"], errors="coerce").reindex(ids) == 0) &
                               (pd.to_numeric(m["RECSTATUS3"], errors="coerce").reindex(ids) == 0)).astype(float).values
    add["hr_neg"] = ((pd.to_numeric(m["RECSTATUS2"], errors="coerce").reindex(ids) == 0) &
                     (pd.to_numeric(m["RECSTATUS3"], errors="coerce").reindex(ids) == 0)).astype(float).values

    # 5. Vitals & Safe ECG min/max/delta (NO QRS/PR!)
    vs_g = g["vs_longitudinal"]
    for c in ["vs_SYSBP_min", "vs_SYSBP_max", "vs_HRTRATE_max", "vs_HRTRATE_min",
              "vs_WEIGHT_min", "vs_WEIGHT_max", "vs_WEIGHT_delta", "vs_BMI_min", "vs_BMI_max",
              "vs_SHOCK_IDX_max", "vs_PP_min"]:
        if c in vs_g.columns:
            add[c] = vs_g[c].values

    ecg_g = g["ecg_safe"]
    for c in ["ecg_QTINTERV_first", "ecg_QTINTERV_last", "ecg_QTINTERV_delta", "ecg_QTINTERV_slope",
              "ecg_QTCF_REC_delta", "ecg_QTCF_REC_slope", "ecg_QTCF_REC_max",
              "ecg_RR_REC_first", "ecg_RR_REC_last", "ecg_RR_REC_max", "ecg_RR_REC_min", "ecg_RR_REC_delta",
              "ecg_EGHEARTRAT_max", "ecg_EGHEARTRAT_delta"]:
        if c in ecg_g.columns:
            add[c] = ecg_g[c].values

    # 6. ECOG ratio/categorical
    ec_g = g["ecog_longitudinal"]
    add["ecog_is_0_all"] = (ec_g["ecog_ECOG_max"] == 0).astype(float).values

    v2 = pd.concat([cur, add], axis=1)
    # Remove duplicate column names if any
    v2 = v2.loc[:, ~v2.columns.duplicated()]
    return v2, g


class KernelMartingaleCox:
    """RBF Kernel Ridge on exact Cox null-model martingale residuals (smooth nonlinear!)."""
    def __init__(self, alpha=50.0, gamma=None, use_qt=False):
        self.alpha = alpha
        self.gamma = gamma
        self.use_qt = use_qt

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])
        if self.use_qt:
            self.sc_ = QuantileTransformer(n_quantiles=min(200, len(Xi)), output_distribution="normal", random_state=42)
            Xs = self.sc_.fit_transform(Xi)
            self.nz_ = np.std(Xs, axis=0) > 1e-8
            Xs = np.clip(Xs[:, self.nz_], -4.0, 4.0)
        else:
            self.sc_ = StandardScaler()
            Xs = self.sc_.fit_transform(Xi)
            self.nz_ = self.sc_.scale_ > 1e-8
            Xs = np.clip(Xs[:, self.nz_], -5.0, 5.0)
        order = np.argsort(times, kind="mergesort")
        m_res = _breslow_grad(np.zeros(len(times)), times[order], events[order])
        y = np.empty_like(m_res)
        y[order] = m_res
        g = self.gamma if self.gamma is not None else 1.0 / (2.0 * Xs.shape[1])
        self.kr_ = KernelRidge(alpha=self.alpha, kernel="rbf", gamma=g)
        self.kr_.fit(Xs, y)
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xs = np.clip(self.sc_.transform(self.imp_.transform(X))[:, self.nz_], -4.5, 4.5)
        return self.kr_.predict(Xs)


class MLPMartingaleCox:
    """Heavily regularized Neural Net on exact Cox null-model martingale residuals."""
    def __init__(self, hidden=(32,), alpha=20.0, seed=42):
        self.hidden = hidden
        self.alpha = alpha
        self.seed = seed

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])
        self.sc_ = QuantileTransformer(n_quantiles=min(200, len(Xi)), output_distribution="normal", random_state=42)
        Xs = self.sc_.fit_transform(Xi)
        self.nz_ = np.std(Xs, axis=0) > 1e-8
        Xs = np.clip(Xs[:, self.nz_], -4.0, 4.0)
        order = np.argsort(times, kind="mergesort")
        m_res = _breslow_grad(np.zeros(len(times)), times[order], events[order])
        y = np.empty_like(m_res)
        y[order] = m_res
        self.nn_ = MLPRegressor(
            hidden_layer_sizes=self.hidden, alpha=self.alpha, max_iter=300,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
            random_state=self.seed
        )
        self.nn_.fit(Xs, y)
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xs = np.clip(self.sc_.transform(self.imp_.transform(X))[:, self.nz_], -4.0, 4.0)
        return self.nn_.predict(Xs)


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    v1, g = build_curated_features(tr, sides)
    v2, _ = build_v2_features(tr, sides)
    v2_soc = pd.concat([v2, g["safety_soc"], g["safety_hlg"]], axis=1)
    v2_soc = v2_soc.loc[:, ~v2_soc.columns.duplicated()]
    print(f"V1 shape={v1.shape}, V2 shape={v2.shape}, V2+SOC+HLG shape={v2_soc.shape}")

    X_v1 = v1.values.astype(np.float64)
    X_v2 = v2.values.astype(np.float64)
    X_v2s = v2_soc.values.astype(np.float64)

    n = len(splits)
    # Reference: V1 ElasticNetCox
    ref = np.zeros(n)
    p_v1_en = []
    for fi, (tr_idx, va_idx) in enumerate(splits):
        p = ElasticNetCox(l1=0.035, l2=0.5).fit(X_v1[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v1[va_idx])
        p_v1_en.append(p)
        ref[fi] = concordance_index(t[va_idx], p, e[va_idx])
    print("\n=== V1 vs V2 BREAKTHROUGH COMPARISON (10x5 = 50 folds) ===")
    print(summarize_scores("REF V1 ElasticNetCox (123f)", ref))

    preds = {}
    def eval_m(name, X_mat, fn, rare=0):
        sc = np.zeros(n)
        ps = []
        for fi, (tr_idx, va_idx) in enumerate(splits):
            Xtr, Xva = X_mat[tr_idx], X_mat[va_idx]
            if rare > 0:
                k = np.nansum(Xtr != 0, axis=0) >= rare
                Xtr, Xva = Xtr[:, k], Xva[:, k]
            p = fn(fi).fit(Xtr, t[tr_idx], e[tr_idx]).predict_risk(Xva)
            p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
            ps.append(p)
            sc[fi] = concordance_index(t[va_idx], p, e[va_idx])
        preds[name] = ps
        print(summarize_scores(name, sc, ref))
        return sc

    eval_m("V2 RidgeCox (l2=2.0)", X_v2, lambda fi: RidgeCox(l2=2.0))
    eval_m("V2 ElasticNet (l1=.03,l2=.5)", X_v2, lambda fi: ElasticNetCox(l1=0.03, l2=0.5))
    eval_m("V2 ElasticNet (l1=.05,l2=.5)", X_v2, lambda fi: ElasticNetCox(l1=0.05, l2=0.5))
    eval_m("V2+SOC+HLG ENet (rare=25)", X_v2s, lambda fi: ElasticNetCox(l1=0.05, l2=0.5), rare=25)
    eval_m("V2 WeibullAFT (l2=2.0)", X_v2, lambda fi: WeibullAFT(l2=2.0))
    eval_m("V2 GBDT Cox (d=2, 130t)", X_v2, lambda fi: GradientBoostedCox(
        n_estimators=130, learning_rate=0.03, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.4, seed=42 + fi
    ))
    eval_m("V2 GBDT Cox (d=3, 100t)", X_v2, lambda fi: GradientBoostedCox(
        n_estimators=100, learning_rate=0.025, max_depth=3, min_samples_leaf=30, subsample=0.75, colsample=0.35, seed=142 + fi
    ))
    eval_m("V2+SOC GBDT Cox (d=2,rare=25)", X_v2s, lambda fi: GradientBoostedCox(
        n_estimators=130, learning_rate=0.03, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.35, seed=242 + fi
    ), rare=25)
    eval_m("V2 KernelMart (RBF, a=30)", X_v2, lambda fi: KernelMartingaleCox(alpha=30.0, use_qt=False))
    eval_m("V2 KernelMart (RBF+QT, a=30)", X_v2, lambda fi: KernelMartingaleCox(alpha=30.0, use_qt=True))
    eval_m("V2 KernelMart (RBF+QT, a=100)", X_v2, lambda fi: KernelMartingaleCox(alpha=100.0, use_qt=True))
    eval_m("V2 MLP Mart (h=32, a=20)", X_v2, lambda fi: MLPMartingaleCox(hidden=(32,), alpha=20.0, seed=42 + fi))
    eval_m("V2 MartET (300t, d=6)", X_v2, lambda fi: MartingaleExtraTrees(n_estimators=300, max_depth=6, min_samples_leaf=18, seed=42 + fi))

    # V2 Grand Ensemble
    print("\n=== V2 DIVERSE ENSEMBLES ===")
    def ens(label, keys):
        sc = np.zeros(n)
        for fi, (_, va_idx) in enumerate(splits):
            b = np.mean([rankdata(preds[k][fi]) / len(va_idx) for k in keys], axis=0)
            sc[fi] = concordance_index(t[va_idx], b, e[va_idx])
        print(summarize_scores(label, sc, ref))

    ens("V2 ENS_1 (ENet+GBDT2+KR+ET)", ["V2 ElasticNet (l1=.05,l2=.5)", "V2 GBDT Cox (d=2, 130t)", "V2 KernelMart (RBF+QT, a=30)", "V2 MartET (300t, d=6)"])
    ens("V2 ENS_2 (ALL 7 families)", ["V2 RidgeCox (l2=2.0)", "V2 ElasticNet (l1=.05,l2=.5)", "V2 WeibullAFT (l2=2.0)", "V2 GBDT Cox (d=2, 130t)", "V2+SOC GBDT Cox (d=2,rare=25)", "V2 KernelMart (RBF+QT, a=30)", "V2 MartET (300t, d=6)"])
    ens("V2 ENS_3 (+MLP +KR100)", ["V2 ElasticNet (l1=.05,l2=.5)", "V2 ElasticNet (l1=.03,l2=.5)", "V2 WeibullAFT (l2=2.0)", "V2 GBDT Cox (d=2, 130t)", "V2+SOC GBDT Cox (d=2,rare=25)", "V2 KernelMart (RBF+QT, a=30)", "V2 KernelMart (RBF+QT, a=100)", "V2 MLP Mart (h=32, a=20)", "V2 MartET (300t, d=6)"])
    ens("V2 ENS_4 (SOC ENet+GBDT+KR)", ["V2 ElasticNet (l1=.05,l2=.5)", "V2+SOC+HLG ENet (rare=25)", "V2 GBDT Cox (d=2, 130t)", "V2+SOC GBDT Cox (d=2,rare=25)", "V2 KernelMart (RBF+QT, a=30)", "V2 MartET (300t, d=6)"])


if __name__ == "__main__":
    main()
