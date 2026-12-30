from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, stdtr
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, make_cv_splits, summarize_scores
from hunt_v4 import build_v4_features
from validate_v4_final import get_trial_invariant_cols
from lab_v5_aft_breakthrough import ElasticNetLogLogisticAFT, ElasticNetLogNormalAFT, GradientBoostedLogLogisticAFT
from lab_v5_push_065 import GradientBoostedLogNormalAFT


def build_v6_features(main_df, sides):
    """
    V6: Trial-Invariant V4 (223f) + deep oncology setting-stratified PriorMED/PriorRAD/PriorSUR
    features + nonlinear transforms + cross-table therapy-gap & relapse velocity biomarkers.
    """
    v4, g = build_v4_features(main_df, sides)
    ti_cols = get_trial_invariant_cols(v4.columns.tolist())
    ids = main_df["USUBJID"].values
    idx = v4.index
    m = main_df.set_index("USUBJID")
    sid = pd.to_numeric(m["STAGEINITDAY"], errors="coerce").reindex(ids)

    add = pd.DataFrame(index=idx)

    # 1. Deep Setting-Stratified & Reason-Stratified PriorMED timelines
    pm = sides.get("PriorMED", pd.DataFrame())
    if len(pm) > 0 and "USUBJID" in pm.columns:
        pm = pm[pm["USUBJID"].isin(ids)].copy()
        for c in ["PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
            pm[c] = pd.to_numeric(pm[c], errors="coerce") if c in pm.columns else np.nan
        pm["dur"] = np.clip(pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"], 0, None)
        pm = pm.sort_values(["USUBJID", "PTMEDSTARTDAY"], kind="mergesort")

        # Separate by PTMEDSET (1, 2, 3) -> exact start/end recency & total duration per setting!
        for s_val in [1, 2, 3]:
            sub = pm[pm["PTMEDSET"] == s_val]
            if len(sub) > 0:
                gs = sub.groupby("USUBJID")
                s_end = gs["PTMEDENDDAY"].max().reindex(ids)
                s_start = gs["PTMEDSTARTDAY"].max().reindex(ids)
                s_dur = gs["dur"].sum().reindex(ids).fillna(0.0)
                add[f"pm_s{s_val}_log_end_rec"] = np.log1p(np.clip(-s_end, 0, None)).values
                add[f"pm_s{s_val}_log_start_rec"] = np.log1p(np.clip(-s_start, 0, None)).values
                add[f"pm_s{s_val}_log_dur"] = np.log1p(s_dur).values
                add[f"pm_s{s_val}_bresp_last"] = gs["PTMEDBRESP"].last().reindex(ids).values
            else:
                for suf in ["log_end_rec", "log_start_rec", "log_dur", "bresp_last"]:
                    add[f"pm_s{s_val}_{suf}"] = np.nan

        # Separate by PTMEDREAS (1 vs 2: e.g. progression-driven stop vs completed/toxicity!)
        for r_val in [1, 2]:
            sub = pm[pm["PTMEDREAS"] == r_val]
            if len(sub) > 0:
                gr = sub.groupby("USUBJID")
                r_end = gr["PTMEDENDDAY"].max().reindex(ids)
                r_start = gr["PTMEDSTARTDAY"].max().reindex(ids)
                add[f"pm_r{r_val}_log_end_rec"] = np.log1p(np.clip(-r_end, 0, None)).values
                add[f"pm_r{r_val}_log_start_rec"] = np.log1p(np.clip(-r_start, 0, None)).values
                add[f"pm_r{r_val}_log_dur"] = np.log1p(gr["dur"].sum().reindex(ids).fillna(0.0)).values
            else:
                for suf in ["log_end_rec", "log_start_rec", "log_dur"]:
                    add[f"pm_r{r_val}_{suf}"] = np.nan

        # Per-drug recency for key drugs (1..5)
        for d_val in [1, 2, 3, 4, 5]:
            sub = pm[pm["PTMEDNAM"] == d_val]
            if len(sub) > 0:
                gd = sub.groupby("USUBJID")
                add[f"pm_d{d_val}_log_start_rec"] = np.log1p(np.clip(-gd["PTMEDSTARTDAY"].max().reindex(ids), 0, None)).values
                add[f"pm_d{d_val}_log_dur"] = np.log1p(gd["dur"].sum().reindex(ids).fillna(0.0)).values

        # Recent line density (lines started/ended in last 1y, 2y) & max gap between lines
        add["pm_lines_last_365d"] = pm[pm["PTMEDENDDAY"] >= -365].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        add["pm_lines_last_730d"] = pm[pm["PTMEDENDDAY"] >= -730].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        add["pm_lines_start_365d"] = pm[pm["PTMEDSTARTDAY"] >= -365].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        add["pm_lines_start_730d"] = pm[pm["PTMEDSTARTDAY"] >= -730].groupby("USUBJID").size().reindex(ids).fillna(0.0).values

        # Last line drug identity & setting & duration vs earlier average
        gpm = pm.groupby("USUBJID")
        last_dur = gpm["dur"].last().reindex(ids)
        mean_dur = gpm["dur"].mean().reindex(ids)
        add["pm_dur_accel"] = (last_dur - mean_dur).values
        add["pm_first_dur"] = np.log1p(gpm["dur"].first().reindex(ids).fillna(0.0)).values
        last_set = gpm["PTMEDSET"].last().reindex(ids)
        last_reas = gpm["PTMEDREAS"].last().reindex(ids)
        for v_s in [1, 2, 3]:
            add[f"pm_last_set_is_{v_s}"] = (last_set == v_s).astype(float).values
        add["pm_last_reas_is_2"] = (last_reas == 2).astype(float).values
        add["pm_last_reas_is_1"] = (last_reas == 1).astype(float).values
        # Time from initial diagnosis to FIRST systemic therapy (primary endocrine vs de novo!)
        first_s = gpm["PTMEDSTARTDAY"].min().reindex(ids)
        gap_init_pm1 = np.clip((first_s - sid).values, 0.0, None)
        add["pm_log_gap_init_to_pm1"] = np.log1p(gap_init_pm1)
        add["pm_early_tx_90d"] = (gap_init_pm1 <= 90).astype(float)

        # Endocrine-resistance proxy: short prior tx duration AND recent stop
        end_last = gpm["PTMEDENDDAY"].max().reindex(ids).values
        tot_dur = gpm["dur"].sum().reindex(ids).fillna(0.0).values
        add["pm_end_res_score"] = (-np.log1p(np.clip(-end_last, 0, None))) - 0.5 * np.log1p(tot_dur)

    # 2. Deep PriorRAD setting-stratified & location-specific recency
    pr = sides.get("PriorRAD", pd.DataFrame())
    if len(pr) > 0 and "USUBJID" in pr.columns:
        pr = pr[pr["USUBJID"].isin(ids)].copy()
        for c in ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]:
            pr[c] = pd.to_numeric(pr[c], errors="coerce") if c in pr.columns else np.nan
        for s_val in [1, 2, 3]:
            sub = pr[pr["RADIOSET"] == s_val]
            if len(sub) > 0:
                add[f"pr_s{s_val}_log_end_rec"] = np.log1p(np.clip(-sub.groupby("USUBJID")["RADIOENDDAY"].max().reindex(ids), 0, None)).values
        add["pr_within_180d"] = (pr.groupby("USUBJID")["RADIOENDDAY"].max().reindex(ids) >= -180).astype(float).fillna(0.0).values
        add["pr_within_730d"] = (pr.groupby("USUBJID")["RADIOENDDAY"].max().reindex(ids) >= -730).astype(float).fillna(0.0).values
        pr_first = pr.groupby("USUBJID")["RADIOSTARTDAY"].min().reindex(ids)
        add["pr_log_gap_init_to_rad1"] = np.log1p(np.clip((pr_first - sid).values, 0.0, None))

    # 3. Cross-modality Disease-Free Interval & Recurrence Timing!
    ps = sides.get("PriorSUR", pd.DataFrame())
    if len(ps) > 0 and "USUBJID" in ps.columns:
        ps = ps[ps["USUBJID"].isin(ids)].copy()
        ps["SURGERYDAY"] = pd.to_numeric(ps["SURGERYDAY"], errors="coerce")
        ps_first = ps.groupby("USUBJID")["SURGERYDAY"].min().reindex(ids)
        ps_last = ps.groupby("USUBJID")["SURGERYDAY"].max().reindex(ids)
        add["ps_log_gap_init_to_sur1"] = np.log1p(np.clip((ps_first - sid).values, 0.0, None))
        # Exact surgery-to-recent-treatment recurrence interval (gold-standard breast cancer DFI!)
        if len(pm) > 0 and "pm_start_last" in v4.columns:
            gap_sur_pm = np.clip((v4["pm_start_last"].values - ps_first.values), 0.0, None)
            add["dfi_sur1_to_pm_last_log"] = np.log1p(gap_sur_pm)
        if len(pr) > 0 and "pr_last_end_day" in v4.columns:
            gap_sur_pr = np.clip((v4["pr_last_end_day"].values - ps_first.values), 0.0, None)
            add["dfi_sur1_to_pr_last_log"] = np.log1p(gap_sur_pr)
        # De novo metastatic proxy (surgery never performed OR within 30d of diagnosis)
        add["ps_no_surgery"] = (~idx.isin(ps["USUBJID"].unique())).astype(float)

    # 4. Longitudinal Day-99 Exponentially Recency-Weighted Signals (VS, ECOG, ECG, QS)
    for tbl, dcol, cols in [
        ("ECOG", "ECOGDAY", ["ECOG"]),
        ("VS", "VSTESTDAY", ["SYSBP", "HRTRATE", "WEIGHT"]),
        ("ECG", "ECGDAY", ["QTCFTIME", "QTINTERV", "EGHEARTRAT"]),
        ("QS1", "QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
        ("QS2", "QSDAY", ["SCORE4", "SCORE5"]),
    ]:
        df = sides.get(tbl, pd.DataFrame())
        if len(df) > 0 and "USUBJID" in df.columns:
            dd = df[df["USUBJID"].isin(ids)].copy()
            dd[dcol] = pd.to_numeric(dd[dcol], errors="coerce")
            # Exponential decay weight toward Day 99 (half-life ~ 45 days)
            dd["_w"] = np.exp((np.clip(dd[dcol], -100, 99) - 99.0) / 60.0)
            for c in cols:
                if c in ["QTCFTIME"]:
                    # Use Fridericia recovery!
                    qt = pd.to_numeric(dd["QTINTERV"], errors="coerce")
                    hr = pd.to_numeric(dd["EGHEARTRAT"], errors="coerce")
                    rr = pd.to_numeric(dd["RRINTERV"], errors="coerce").fillna(60000.0 / hr.replace(0.0, np.nan))
                    qtc_est = qt / np.power(np.clip(rr / 1000.0, 0.2, 3.0), 1.0 / 3.0)
                    val = pd.to_numeric(dd[c], errors="coerce").fillna(qtc_est)
                else:
                    val = pd.to_numeric(dd[c], errors="coerce")
                dd["_xv"] = val
                ok = dd[val.notna()]
                if len(ok) > 0:
                    num = (ok["_xv"] * ok["_w"]).groupby(ok["USUBJID"]).sum()
                    den = ok["_w"].groupby(ok["USUBJID"]).sum()
                    wavg = (num / np.maximum(den, 1e-12)).reindex(ids)
                    add[f"ewm_{tbl}_{c}"] = wavg.values
                    # Deviation of Day-99-weighted value from baseline!
                    first_v = ok.sort_values(["USUBJID", dcol]).groupby("USUBJID")["_xv"].first().reindex(ids)
                    add[f"ewm_chg_{tbl}_{c}"] = (wavg - first_v).values

    # 5. Composite clinical prognostic index (Nottingham/MONALEESA-inspired continuous score!)
    add["n_visceral_proxy"] = (v4["METALOC4"].fillna(0) + v4["METALOC5"].fillna(0) + v4["METALOC6"].fillna(0))
    add["only_non_liver_met"] = ((v4["meta_site_count"] > 0) & (v4["METALOC4"].fillna(0) == 0)).astype(float)
    add["high_grade_liver"] = ((v4["HISTGRAD"] >= 3) & (v4["METALOC4"] == 1)).astype(float)
    add["er_pos_pr_pos_bone"] = ((v4["RECSTATUS2"] == 1) & (v4["RECSTATUS3"] == 1) & (v4["bone_only"] == 1)).astype(float)

    base_ti = v4[ti_cols].copy()
    v6 = pd.concat([base_ti, add], axis=1)
    v6 = v6.loc[:, ~v6.columns.duplicated()]
    return v6, base_ti


class ElasticNetStudentTAFT:
    """Heavy-tailed Student-t (df=nu) Elastic-Net AFT MLE on log(T) — captures durable long-term responders!"""
    def __init__(self, nu=4.0, l1=0.05, l2=1.0, eps=1e-4, max_iter=250):
        self.nu = float(nu)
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
        nu = self.nu
        c_log = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(nu * np.pi)

        def obj(params):
            b0 = params[0]
            log_s = np.clip(params[1], -2.0, 2.0)
            s = np.exp(log_s)
            beta = params[2:]
            mu = b0 + Xs @ beta
            z = np.clip((log_t - mu) / s, -12.0, 12.0)
            # Event log pdf: c_log - log_s - ((nu+1)/2)*log(1 + z^2/nu)
            t_sq = 1.0 + (z * z) / nu
            log_pdf = c_log - log_s - 0.5 * (nu + 1.0) * np.log(t_sq)
            pdf = np.exp(log_pdf + log_s)
            # Censored survival S(z) = 1 - F_t(z) = F_t(-z)
            S_z = np.maximum(stdtr(nu, -z), 1e-12)
            nll = -np.sum(e * log_pdf + (1.0 - e) * np.log(S_z)) / n_ev
            sq = np.sqrt(beta * beta + self.eps)
            nll += 0.5 * self.l2 * np.dot(beta, beta) + self.l1 * np.sum(sq)
            # d(-log pdf)/dz = (nu+1)*z / (nu + z^2); d(-log S)/dz = pdf / S
            d_ev = (nu + 1.0) * z / (nu + z * z)
            d_cen = pdf / S_z
            d_nll_dz = (e * d_ev + (1.0 - e) * d_cen) / n_ev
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


class GradientBoostedPairwiseCIndex:
    """Direct Harrell's C-index gradient-boosted trees via sampled permissible pairs!"""
    def __init__(self, n_estimators=180, learning_rate=0.03, max_depth=3, min_samples_leaf=28,
                 colsample=0.35, temp=0.6, pairs_per_event=10, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.colsample = colsample
        self.temp = temp
        self.pairs_per_event = pairs_per_event
        self.seed = seed

    def fit(self, X, times, events):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])

        t = np.asarray(times, dtype=np.float64)
        e = np.asarray(events, dtype=np.int64)
        n, p = Xi.shape
        ev_idx = np.where(e == 1)[0]
        # Pre-index later sets for fast per-round sampling
        later_map = [np.where(t > t[i])[0] for i in ev_idx]

        r = np.zeros(n, dtype=np.float64)
        self.trees_ = []
        self.cols_ = []
        inv_t = 1.0 / self.temp

        for _ in range(self.n_estimators):
            grad = np.zeros(n, dtype=np.float64)
            cnt = np.zeros(n, dtype=np.float64)
            # Sample fresh pairs every boosting iteration (LambdaRank-style stochastic C-index!)
            for ei, lat in zip(ev_idx, later_map):
                if len(lat) == 0:
                    continue
                k = min(len(lat), self.pairs_per_event)
                js = rng.choice(lat, size=k, replace=False)
                diff = np.clip((r[ei] - r[js]) * inv_t, -15.0, 15.0)
                w = 1.0 / (1.0 + np.exp(diff))  # high when misranked (r[ei] < r[js])!
                grad[ei] += np.sum(w)
                cnt[ei] += k
                np.add.at(grad, js, -w)
                np.add.at(cnt, js, 1.0)
            active = cnt > 0
            g_norm = np.zeros(n, dtype=np.float64)
            g_norm[active] = grad[active] / np.sqrt(cnt[active])
            c_idx = rng.choice(p, size=max(1, int(self.colsample * p)), replace=False)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 1_000_000))
            )
            tree.fit(Xi[active][:, c_idx], g_norm[active])
            pred = tree.predict(Xi[:, c_idx])
            pred -= pred.mean()
            r += self.learning_rate * pred
            self.trees_.append(tree)
            self.cols_.append(c_idx)
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xi = self.imp_.transform(X)
        r = np.zeros(len(Xi), dtype=np.float64)
        for tree, c_idx in zip(self.trees_, self.cols_):
            r += self.learning_rate * tree.predict(Xi[:, c_idx])
        return r


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values.astype(np.float64)
    e = tr["PROGRESS"].values.astype(np.int64)
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    v6, v4_ti = build_v6_features(tr, sides)
    X_v4 = v4_ti.values.astype(np.float64)
    X_v6 = v6.values.astype(np.float64)
    n = len(splits)
    print(f"V4 Trial-Invariant={X_v4.shape[1]}f | V6 Deep PriorTx+EWM={X_v6.shape[1]}f")

    def ev(Xm, fn):
        sc = np.zeros(n); ps = []
        for fi, (tr_idx, va_idx) in enumerate(splits):
            p = np.nan_to_num(fn(fi).fit(Xm[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(Xm[va_idx]), nan=0.0)
            ps.append(p); sc[fi] = concordance_index(t[va_idx], p, e[va_idx])
        return sc, ps

    print("\n=== V6 BREAKTHROUGH LAB (50 FOLDS) ===")
    ref, p_v4_ll = ev(X_v4, lambda fi: ElasticNetLogLogisticAFT(l1=0.05, l2=1.0))
    print(summarize_scores("REF V5 EN-LogLogAFT (223f)", ref))

    # 1. Test V6 features vs V4 features!
    s_v6_ll, p_v6_ll = ev(X_v6, lambda fi: ElasticNetLogLogisticAFT(l1=0.07, l2=1.0))
    print(summarize_scores("V6 EN-LogLogAFT (l1=.07)", s_v6_ll, ref))
    s_v6_ll2, p_v6_ll2 = ev(X_v6, lambda fi: ElasticNetLogLogisticAFT(l1=0.10, l2=1.0))
    print(summarize_scores("V6 EN-LogLogAFT (l1=.10)", s_v6_ll2, ref))
    s_v6_ln, p_v6_ln = ev(X_v6, lambda fi: ElasticNetLogNormalAFT(l1=0.07, l2=1.0))
    print(summarize_scores("V6 EN-LogNormAFT (l1=.07)", s_v6_ln, ref))

    # 2. Test HEAVY-TAILED Student-t AFT (df=4 & df=2.5)!
    s_st4_v4, p_st4_v4 = ev(X_v4, lambda fi: ElasticNetStudentTAFT(nu=4.0, l1=0.05, l2=1.0))
    print(summarize_scores("V4 EN-StudentT(df=4) AFT", s_st4_v4, ref))
    s_st4_v6, p_st4_v6 = ev(X_v6, lambda fi: ElasticNetStudentTAFT(nu=4.0, l1=0.07, l2=1.0))
    print(summarize_scores("V6 EN-StudentT(df=4) AFT", s_st4_v6, ref))
    s_st2_v6, p_st2_v6 = ev(X_v6, lambda fi: ElasticNetStudentTAFT(nu=2.5, l1=0.07, l2=1.0))
    print(summarize_scores("V6 EN-StudentT(df=2.5) AFT", s_st2_v6, ref))

    # 3. Test Direct LambdaRank-style Pairwise C-index GBDT!
    s_prk_v4, p_prk_v4 = ev(X_v4, lambda fi: GradientBoostedPairwiseCIndex(n_estimators=180, learning_rate=0.03, max_depth=3, min_samples_leaf=28, colsample=0.35, seed=42+fi))
    print(summarize_scores("V4 GBDT Pairwise-C (1s)", s_prk_v4, ref))
    s_prk_v6, p_prk_v6 = ev(X_v6, lambda fi: GradientBoostedPairwiseCIndex(n_estimators=180, learning_rate=0.03, max_depth=3, min_samples_leaf=28, colsample=0.30, seed=42+fi))
    print(summarize_scores("V6 GBDT Pairwise-C (1s)", s_prk_v6, ref))

    # 4. V6 GBDT LogLogAFT & LogNormAFT (2 seeds)
    p_gbll_v6, p_gbln_v6 = [], []
    for fi, (tr_idx, va_idx) in enumerate(splits):
        p_gbll_v6.append(np.mean([GradientBoostedLogLogisticAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=30, subsample=0.75, colsample=0.28, scale=0.85, seed=42+fi+1000*s).fit(X_v6[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v6[va_idx]) for s in range(2)], axis=0))
        p_gbln_v6.append(np.mean([GradientBoostedLogNormalAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=30, subsample=0.75, colsample=0.28, scale=0.95, seed=542+fi+1000*s).fit(X_v6[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v6[va_idx]) for s in range(2)], axis=0))
    s_gbll_v6 = np.array([concordance_index(t[va], p_gbll_v6[fi], e[va]) for fi, (_, va) in enumerate(splits)])
    s_gbln_v6 = np.array([concordance_index(t[va], p_gbln_v6[fi], e[va]) for fi, (_, va) in enumerate(splits)])
    print(summarize_scores("V6 GBDT LogLog d=3 (2s)", s_gbll_v6, ref))
    print(summarize_scores("V6 GBDT LogNorm d=3 (2s)", s_gbln_v6, ref))

    # 5. Grand V6 Ensembles vs REF (0.64408) & V5 target (0.64634)!
    print("\n=== V6 GRAND ENSEMBLES (UNIFORM RANK) ===")
    def ens(label, plist, weights):
        w = np.asarray(weights) / np.sum(weights)
        sc = np.zeros(n)
        for fi, (_, va_idx) in enumerate(splits):
            b = sum(wi * (rankdata(p[fi]) / len(va_idx)) for wi, p in zip(w, plist))
            sc[fi] = concordance_index(t[va_idx], b, e[va_idx])
        print(summarize_scores(label, sc, ref))

    ens("V6_A: LL6+LN6+ST4+GBLL6+GBLN6", [p_v6_ll, p_v6_ln, p_st4_v6, p_gbll_v6, p_gbln_v6], [0.22, 0.16, 0.22, 0.22, 0.18])
    ens("V6_B: +PairwiseC6 (all V6)", [p_v6_ll, p_v6_ln, p_st4_v6, p_gbll_v6, p_gbln_v6, p_prk_v6], [0.20, 0.14, 0.18, 0.18, 0.14, 0.16])
    ens("V6_C: V4+V6 DualView+ST4+Prk", [p_v4_ll, p_v6_ll, p_st4_v4, p_st4_v6, p_gbll_v6, p_gbln_v6, p_prk_v4, p_prk_v6], [0.12, 0.12, 0.12, 0.12, 0.16, 0.12, 0.12, 0.12])
    ens("V6_D: ST4(v4+v6)+Pairwise+GBLL", [p_st4_v4, p_st4_v6, p_prk_v4, p_prk_v6, p_gbll_v6, p_gbln_v6], [0.18, 0.18, 0.16, 0.16, 0.18, 0.14])


if __name__ == "__main__":
    main()
