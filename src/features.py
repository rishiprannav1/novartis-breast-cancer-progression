import numpy as np
import pandas as pd


def _safe_slope(days, vals):
    """OLS slope of vals vs days (in months = day/30). Returns NaN if <2 valid points or 0 variance."""
    d = np.asarray(days, dtype=np.float64) / 30.0
    v = np.asarray(vals, dtype=np.float64)
    m = np.isfinite(d) & np.isfinite(v)
    if m.sum() < 2:
        return np.nan
    d = d[m]
    v = v[m]
    dc = d - d.mean()
    denom = np.dot(dc, dc)
    if denom < 1e-10:
        return np.nan
    return float(np.dot(dc, v - v.mean()) / denom)


def _agg_longitudinal(df, all_ids, day_col, value_cols, prefix, include_counts=False):
    """
    Fast, defensive longitudinal aggregator for tables with 0..n rows per USUBJID.
    Returns DataFrame indexed by USUBJID (aligned to all_ids).
    """
    out = pd.DataFrame(index=pd.Index(all_ids, name="USUBJID"))
    if df is None or len(df) == 0 or "USUBJID" not in df.columns:
        for c in value_cols:
            for s in ["first", "last", "delta", "pct_chg", "slope", "min", "max", "mean", "std"]:
                out[f"{prefix}_{c}_{s}"] = np.nan
        if include_counts:
            out[f"{prefix}_n_rows"] = 0.0
            out[f"{prefix}_last_day"] = np.nan
            out[f"{prefix}_span_day"] = np.nan
        return out

    sub = df.copy()
    sub = sub[sub["USUBJID"].isin(all_ids)].copy()
    if len(sub) == 0:
        for c in value_cols:
            for s in ["first", "last", "delta", "pct_chg", "slope", "min", "max", "mean", "std"]:
                out[f"{prefix}_{c}_{s}"] = np.nan
        if include_counts:
            out[f"{prefix}_n_rows"] = 0.0
            out[f"{prefix}_last_day"] = np.nan
            out[f"{prefix}_span_day"] = np.nan
        return out

    sub[day_col] = pd.to_numeric(sub[day_col], errors="coerce")
    for c in value_cols:
        if c in sub.columns:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
        else:
            sub[c] = np.nan

    sub = sub.sort_values(["USUBJID", day_col], kind="mergesort")
    g = sub.groupby("USUBJID", sort=False)

    if include_counts:
        out[f"{prefix}_n_rows"] = g.size().reindex(all_ids).fillna(0.0).values
        d_first = g[day_col].first().reindex(all_ids)
        d_last = g[day_col].last().reindex(all_ids)
        out[f"{prefix}_last_day"] = d_last.values
        out[f"{prefix}_span_day"] = (d_last - d_first).values

    # Pre-split indices for fast slope computation
    uid_vals = sub["USUBJID"].values
    day_vals = sub[day_col].values
    # Group boundaries
    splits = {}
    if len(uid_vals) > 0:
        start = 0
        cur = uid_vals[0]
        for i in range(1, len(uid_vals)):
            if uid_vals[i] != cur:
                splits[cur] = (start, i)
                cur = uid_vals[i]
                start = i
        splits[cur] = (start, len(uid_vals))

    for c in value_cols:
        s_first = g[c].first().reindex(all_ids)
        s_last = g[c].last().reindex(all_ids)
        s_min = g[c].min().reindex(all_ids)
        s_max = g[c].max().reindex(all_ids)
        s_mean = g[c].mean().reindex(all_ids)
        s_std = g[c].std().reindex(all_ids)
        delta = s_last - s_first
        denom = s_first.replace(0.0, np.nan)
        pct = delta / denom

        out[f"{prefix}_{c}_first"] = s_first.values
        out[f"{prefix}_{c}_last"] = s_last.values
        out[f"{prefix}_{c}_delta"] = delta.values
        out[f"{prefix}_{c}_pct_chg"] = pct.values
        out[f"{prefix}_{c}_min"] = s_min.values
        out[f"{prefix}_{c}_max"] = s_max.values
        out[f"{prefix}_{c}_mean"] = s_mean.values
        out[f"{prefix}_{c}_std"] = s_std.values

        # Slope
        cv = sub[c].values
        slopes = np.full(len(all_ids), np.nan, dtype=np.float64)
        for idx_i, uid in enumerate(all_ids):
            sp = splits.get(uid)
            if sp is not None:
                a, b = sp
                if b - a >= 2:
                    slopes[idx_i] = _safe_slope(day_vals[a:b], cv[a:b])
        out[f"{prefix}_{c}_slope"] = slopes

    return out


def build_feature_groups(main_df, sides):
    """
    Build all feature groups as a dict: {group_name: DataFrame indexed by USUBJID}.
    All operations are row-wise / patient-wise (NO target leakage, NO train-test stats).
    """
    ids = main_df["USUBJID"].values
    idx = pd.Index(ids, name="USUBJID")
    m = main_df.set_index("USUBJID")

    def num_col(c, default=np.nan):
        if c in m.columns:
            return pd.to_numeric(m[c], errors="coerce")
        return pd.Series(default, index=idx, dtype=np.float64)

    groups = {}

    # 1. BASE CLINICAL (Phase 3 Baseline)
    bc = pd.DataFrame(index=idx)
    bc["AGEGROUP"] = num_col("AGEGROUP")
    bc["MENOSTAT"] = num_col("MENOSTAT")
    bc["ETHNIC_1"] = (num_col("ETHNIC") == 1).astype(np.float64)
    bc["STAGEINIT"] = num_col("STAGEINIT")
    sid = num_col("STAGEINITDAY")
    bc["STAGEINITDAY"] = sid
    bc["log_days_since_diag"] = np.log1p(np.clip(-sid, 0, None))
    bc["STAGEBSL"] = num_col("STAGEBSL")
    bc["META"] = num_col("META")
    bc["LOC"] = num_col("LOC")
    meta_cols = [f"METALOC{i}" for i in range(1, 7)]
    for mc in meta_cols:
        bc[mc] = num_col(mc)
    bc["meta_site_count"] = bc[meta_cols].fillna(0).sum(axis=1)
    for rc in ["RECSTATUS1", "RECSTATUS2", "RECSTATUS3"]:
        bc[rc] = num_col(rc)
    hg = num_col("HISTGRAD")
    bc["HISTGRAD"] = hg.where(hg.isin([1, 2, 3, 4]), np.nan)
    for ti in range(1, 5):  # THERAPY5 is all-zero in train
        bc[f"THERAPY{ti}"] = num_col(f"THERAPY{ti}", 0.0)
    bc["therapy_count"] = bc[[f"THERAPY{i}" for i in range(1, 5)]].fillna(0).sum(axis=1)
    bc["therapy_combo_1"] = (bc["THERAPY1"] == 1).astype(np.float64)
    bc["therapy_combo_2"] = (bc["THERAPY2"] == 1).astype(np.float64)
    # Baseline ECOG
    ecog_df = sides.get("ECOG", pd.DataFrame())
    if len(ecog_df) > 0 and "ECOG" in ecog_df.columns:
        ed = ecog_df[ecog_df["USUBJID"].isin(ids)].copy()
        ed["ECOGDAY"] = pd.to_numeric(ed["ECOGDAY"], errors="coerce")
        ed["ECOG"] = pd.to_numeric(ed["ECOG"], errors="coerce")
        ed = ed.sort_values(["USUBJID", "ECOGDAY"], kind="mergesort")
        bc["ECOG_bsl"] = ed.groupby("USUBJID")["ECOG"].first().reindex(ids).values
    else:
        bc["ECOG_bsl"] = np.nan
    groups["base_clinical"] = bc

    # 2. PRIOR THERAPY (PriorMED, PriorRAD, PriorSUR + DFI)
    pt = pd.DataFrame(index=idx)
    # PriorMED
    pm = sides.get("PriorMED", pd.DataFrame())
    if len(pm) > 0 and "USUBJID" in pm.columns:
        pm = pm[pm["USUBJID"].isin(ids)].copy()
        for c in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
            pm[c] = pd.to_numeric(pm[c], errors="coerce") if c in pm.columns else np.nan
        pm["dur"] = np.clip(pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"], 0, None)
        gpm = pm.groupby("USUBJID")
        pt["pm_has_any"] = idx.isin(pm["USUBJID"].unique()).astype(np.float64)
        pt["pm_n_lines"] = gpm.size().reindex(ids).fillna(0.0).values
        pt["pm_n_unique_drugs"] = gpm["PTMEDNAM"].nunique().reindex(ids).fillna(0.0).values
        pt["pm_n_unique_sets"] = gpm["PTMEDSET"].nunique().reindex(ids).fillna(0.0).values
        last_end = gpm["PTMEDENDDAY"].max().reindex(ids)
        first_start = gpm["PTMEDSTARTDAY"].min().reindex(ids)
        pt["pm_last_end_day"] = last_end.values
        pt["pm_log_days_since_last_end"] = np.log1p(np.clip(-last_end, 0, None)).values
        pt["pm_first_start_day"] = first_start.values
        pt["pm_total_dur"] = gpm["dur"].sum().reindex(ids).fillna(0.0).values
        pt["pm_log_total_dur"] = np.log1p(pt["pm_total_dur"])
        pt["pm_max_dur"] = gpm["dur"].max().reindex(ids).values
        pt["pm_end_after_0"] = (last_end >= 0).astype(np.float64).fillna(0.0).values
        pt["pm_best_resp_min"] = gpm["PTMEDBRESP"].min().reindex(ids).values
        pt["pm_best_resp_max"] = gpm["PTMEDBRESP"].max().reindex(ids).values
        for v in [1, 2, 3, 4, 5]:
            pt[f"pm_drug_{v}"] = pm.loc[pm["PTMEDNAM"] == v].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        for v in [1, 2, 3]:
            pt[f"pm_set_{v}"] = pm.loc[pm["PTMEDSET"] == v].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        for v in [1, 2]:
            pt[f"pm_reas_{v}"] = pm.loc[pm["PTMEDREAS"] == v].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        # Disease-free interval proxy: time from initial diagnosis to last prior med end
        pt["dfi_init_to_pm_end"] = (last_end - sid).values
        pt["dfi_init_to_pm_start"] = (first_start - sid).values
    else:
        pt["pm_has_any"] = 0.0
        pt["pm_n_lines"] = 0.0

    # PriorRAD
    pr = sides.get("PriorRAD", pd.DataFrame())
    if len(pr) > 0 and "USUBJID" in pr.columns:
        pr = pr[pr["USUBJID"].isin(ids)].copy()
        for c in ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]:
            pr[c] = pd.to_numeric(pr[c], errors="coerce") if c in pr.columns else np.nan
        pr["dur"] = np.clip(pr["RADIOENDDAY"] - pr["RADIOSTARTDAY"], 0, None)
        gpr = pr.groupby("USUBJID")
        pt["pr_has_any"] = idx.isin(pr["USUBJID"].unique()).astype(np.float64)
        pt["pr_n"] = gpr.size().reindex(ids).fillna(0.0).values
        last_rad = gpr["RADIOENDDAY"].max().reindex(ids)
        pt["pr_last_end_day"] = last_rad.values
        pt["pr_log_days_since_last"] = np.log1p(np.clip(-last_rad, 0, None)).values
        pt["pr_total_dur"] = gpr["dur"].sum().reindex(ids).fillna(0.0).values
        for v in [1, 2, 3]:
            pt[f"pr_set_{v}"] = pr.loc[pr["RADIOSET"] == v].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        for v in [1, 2, 3, 4, 6]:
            pt[f"pr_loc_{v}"] = pr.loc[pr["RADIOLOC"] == v].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        pt["dfi_init_to_pr_end"] = (last_rad - sid).values
    else:
        pt["pr_has_any"] = 0.0
        pt["pr_n"] = 0.0

    # PriorSUR
    ps = sides.get("PriorSUR", pd.DataFrame())
    if len(ps) > 0 and "USUBJID" in ps.columns:
        ps = ps[ps["USUBJID"].isin(ids)].copy()
        for c in ["SURGERYDAY", "SURGERYRESIDIS"]:
            ps[c] = pd.to_numeric(ps[c], errors="coerce") if c in ps.columns else np.nan
        gps = ps.groupby("USUBJID")
        pt["ps_has_any"] = idx.isin(ps["USUBJID"].unique()).astype(np.float64)
        pt["ps_n"] = gps.size().reindex(ids).fillna(0.0).values
        last_sur = gps["SURGERYDAY"].max().reindex(ids)
        first_sur = gps["SURGERYDAY"].min().reindex(ids)
        pt["ps_last_day"] = last_sur.values
        pt["ps_log_days_since_last"] = np.log1p(np.clip(-last_sur, 0, None)).values
        pt["ps_residis_0"] = ps.loc[ps["SURGERYRESIDIS"] == 0].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        pt["ps_residis_1"] = ps.loc[ps["SURGERYRESIDIS"] == 1].groupby("USUBJID").size().reindex(ids).fillna(0.0).values
        pt["dfi_init_to_ps_last"] = (last_sur - sid).values
        pt["dfi_ps_first_to_base"] = (-first_sur).values
    else:
        pt["ps_has_any"] = 0.0
        pt["ps_n"] = 0.0

    pt["prior_total_modalities"] = (pt["pm_has_any"] > 0).astype(float) + (pt["pr_has_any"] > 0).astype(float) + (pt["ps_has_any"] > 0).astype(float)
    groups["prior_therapy"] = pt

    # 3. VS LONGITUDINAL (Vital signs + clinical derived BMI/PP/MAP/ShockIndex)
    vs_raw = sides.get("VS", pd.DataFrame())
    if len(vs_raw) > 0:
        vs_d = vs_raw.copy()
        for c in ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"]:
            vs_d[c] = pd.to_numeric(vs_d[c], errors="coerce") if c in vs_d.columns else np.nan
        # Fill patient-level constant height
        vs_d["HEIGHT"] = vs_d.groupby("USUBJID")["HEIGHT"].transform(lambda s: s.fillna(s.median()))
        vs_d["BMI"] = vs_d["WEIGHT"] / np.square(vs_d["HEIGHT"] / 100.0)
        vs_d["PP"] = vs_d["SYSBP"] - vs_d["DIABP"]
        vs_d["MAP"] = (vs_d["SYSBP"] + 2.0 * vs_d["DIABP"]) / 3.0
        vs_d["SHOCK_IDX"] = vs_d["HRTRATE"] / vs_d["SYSBP"].replace(0.0, np.nan)
    else:
        vs_d = pd.DataFrame(columns=["USUBJID", "VSTESTDAY"])
    vs_feat = _agg_longitudinal(
        vs_d, ids, "VSTESTDAY",
        ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT", "BMI", "PP", "MAP", "SHOCK_IDX"],
        "vs", include_counts=False
    )
    vs_feat["vs_weight_loss_5pct"] = (vs_feat["vs_WEIGHT_pct_chg"] <= -0.05).astype(float)
    vs_feat["vs_weight_gain_3pct"] = (vs_feat["vs_WEIGHT_pct_chg"] >= 0.03).astype(float)
    groups["vs_longitudinal"] = vs_feat

    # 4. ECOG LONGITUDINAL
    ec_feat = _agg_longitudinal(ecog_df, ids, "ECOGDAY", ["ECOG"], "ecog", include_counts=False)
    ec_feat["ecog_worsened"] = (ec_feat["ecog_ECOG_delta"] > 0).astype(float)
    ec_feat["ecog_improved"] = (ec_feat["ecog_ECOG_delta"] < 0).astype(float)
    ec_feat["ecog_ever_ge2"] = (ec_feat["ecog_ECOG_max"] >= 2).astype(float)
    ec_feat["ecog_ever_ge1"] = (ec_feat["ecog_ECOG_max"] >= 1).astype(float)
    groups["ecog_longitudinal"] = ec_feat

    # 5. ECG SAFE (NO QRSINTERV / PRINTERV — 100% STUDYTYPE=1 safe + Fridericia physics recovery!)
    ecg_raw = sides.get("ECG", pd.DataFrame())
    if len(ecg_raw) > 0:
        ecg_d = ecg_raw.copy()
        for c in ["QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT", "QRSINTERV", "PRINTERV"]:
            ecg_d[c] = pd.to_numeric(ecg_d[c], errors="coerce") if c in ecg_d.columns else np.nan
        # Recover RR from HR and QTcF from QT + RR/HR using exact Fridericia formula
        rr_est = 60000.0 / ecg_d["EGHEARTRAT"].replace(0.0, np.nan)
        ecg_d["RR_REC"] = ecg_d["RRINTERV"].fillna(rr_est)
        qtcf_est = ecg_d["QTINTERV"] / np.power(np.clip(ecg_d["RR_REC"] / 1000.0, 0.2, 3.0), 1.0 / 3.0)
        ecg_d["QTCF_REC"] = ecg_d["QTCFTIME"].fillna(qtcf_est)
    else:
        ecg_d = pd.DataFrame(columns=["USUBJID", "ECGDAY"])
    ecg_safe = _agg_longitudinal(
        ecg_d, ids, "ECGDAY",
        ["QTCF_REC", "QTINTERV", "QTINTERCAT", "EGHEARTRAT", "RR_REC"],
        "ecg", include_counts=False
    )
    ecg_safe["ecg_qtcf_ever_ge450"] = (ecg_safe["ecg_QTCF_REC_max"] >= 450).astype(float)
    ecg_safe["ecg_qtcf_ever_ge480"] = (ecg_safe["ecg_QTCF_REC_max"] >= 480).astype(float)
    groups["ecg_safe"] = ecg_safe

    # 6. ECG QRS/PR (QUARANTINED — known missing in STUDYTYPE=1!)
    groups["ecg_qrs_pr"] = _agg_longitudinal(
        ecg_d, ids, "ECGDAY", ["QRSINTERV", "PRINTERV"], "ecg_qp", include_counts=False
    )

    # 7. QS LONGITUDINAL (Patient-reported outcomes QS1 & QS2)
    qs1_feat = _agg_longitudinal(sides.get("QS1", pd.DataFrame()), ids, "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], "qs1", include_counts=False)
    qs2_feat = _agg_longitudinal(sides.get("QS2", pd.DataFrame()), ids, "QSDAY", ["SCORE4", "SCORE5"], "qs2", include_counts=False)
    qs_all = pd.concat([qs1_feat, qs2_feat], axis=1)
    # Sign-aligned QoL composites: SCORE3/4 are symptom burden (higher=worse),
    # SCORE1/2/5 are function/global QoL (higher=better).
    qs_all["qs_func_first"] = qs_all[["qs1_SCORE1_first", "qs1_SCORE2_first", "qs2_SCORE5_first"]].mean(axis=1)
    qs_all["qs_func_last"] = qs_all[["qs1_SCORE1_last", "qs1_SCORE2_last", "qs2_SCORE5_last"]].mean(axis=1)
    qs_all["qs_func_delta"] = qs_all["qs_func_last"] - qs_all["qs_func_first"]
    qs_all["qs_symp_first"] = qs_all[["qs1_SCORE3_first", "qs2_SCORE4_first"]].mean(axis=1)
    qs_all["qs_symp_last"] = qs_all[["qs1_SCORE3_last", "qs2_SCORE4_last"]].mean(axis=1)
    qs_all["qs_symp_delta"] = qs_all["qs_symp_last"] - qs_all["qs_symp_first"]
    qs_all["qs_risk_idx_first"] = qs_all["qs_symp_first"] - qs_all["qs_func_first"]
    qs_all["qs_risk_idx_last"] = qs_all["qs_symp_last"] - qs_all["qs_func_last"]
    qs_all["qs_risk_idx_delta"] = qs_all["qs_risk_idx_last"] - qs_all["qs_risk_idx_first"]
    groups["qs_longitudinal"] = qs_all

    # 8a. SAFETY & BURDEN AGGREGATES (domain-stable)
    sb = pd.DataFrame(index=idx)
    ae = num_col("AEACNRIB")
    sb["ae_rib_1"] = (ae == 1).astype(np.float64)
    sb["ae_rib_2"] = (ae == 2).astype(np.float64)
    sb["ae_rib_any"] = ae.notna().astype(np.float64)
    for col in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]:
        v = num_col(col, 0.0).fillna(0.0)
        sb[col] = v
        sb[f"log_{col}"] = np.log1p(np.clip(v, 0, None))
    sb["has_sae"] = (sb["SAECOUNT"] > 0).astype(np.float64)
    sb["has_ctc"] = (sb["CTCCOUNT"] > 0).astype(np.float64)
    sb["has_any_ae_cnt"] = ((sb["SAECOUNT"] > 0) | (sb["CTCCOUNT"] > 0)).astype(np.float64)
    sb["total_ae_cnt"] = sb["SAECOUNT"] + sb["CTCCOUNT"]
    sb["log_total_ae_cnt"] = np.log1p(sb["total_ae_cnt"])
    sb["sae_share"] = sb["SAECOUNT"] / np.maximum(sb["total_ae_cnt"], 1.0)
    groups["safety_burden"] = sb

    # 8b. SOC / HLG / ATC binary indicators (structural NaN filled with 0; rare cols filtered inside fold later)
    soc_prefixes = ("SAESOC_", "CTCSOC_", "MHSOC_", "CMATC_")
    soc_cols = [c for c in m.columns if c.startswith(soc_prefixes)]
    soc_df = m[soc_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()
    groups["safety_soc"] = soc_df

    hlg_prefixes = ("SAEHLG_", "CTCHLG_", "MHHLG_")
    hlg_cols = [c for c in m.columns if c.startswith(hlg_prefixes)]
    hlg_df = m[hlg_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()
    groups["safety_hlg"] = hlg_df

    # 9. SCHEDULE COUNTS & TIMING (QUARANTINED — may reflect protocol visit schedule!)
    sc = pd.DataFrame(index=idx)
    for name, dcol in [("VS", "VSTESTDAY"), ("ECOG", "ECOGDAY"), ("ECG", "ECGDAY"), ("QS1", "QSDAY"), ("QS2", "QSDAY")]:
        df = sides.get(name, pd.DataFrame())
        if len(df) > 0 and "USUBJID" in df.columns:
            dd = df[df["USUBJID"].isin(ids)].copy()
            dd[dcol] = pd.to_numeric(dd[dcol], errors="coerce")
            g = dd.groupby("USUBJID")
            sc[f"{name}_n"] = g.size().reindex(ids).fillna(0.0).values
            sc[f"{name}_last_day"] = g[dcol].max().reindex(ids).values
            sc[f"{name}_first_day"] = g[dcol].min().reindex(ids).values
            sc[f"{name}_span"] = sc[f"{name}_last_day"] - sc[f"{name}_first_day"]
        else:
            sc[f"{name}_n"] = 0.0
            sc[f"{name}_last_day"] = np.nan
            sc[f"{name}_first_day"] = np.nan
            sc[f"{name}_span"] = np.nan
    sc["total_visits"] = sc[["VS_n", "ECOG_n", "ECG_n", "QS1_n", "QS2_n"]].sum(axis=1)
    groups["schedule_counts"] = sc

    return groups
