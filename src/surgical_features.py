from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import (
    load_raw_data, concordance_index, RidgeCox,
    make_cv_splits, summarize_scores
)
from features import build_feature_groups


def build_curated_features(main_df, sides):
    """
    Compact, clinically grounded, STUDYTYPE=1-safe feature set derived from
    Phase 4 ablation principles (NO QRS/PR, NO schedule counts, NO ultra-rare HLGs).
    """
    g = build_feature_groups(main_df, sides)
    bc = g["base_clinical"]
    pt = g["prior_therapy"]
    vs = g["vs_longitudinal"]
    ec = g["ecog_longitudinal"]
    ecg = g["ecg_safe"]
    qs = g["qs_longitudinal"]
    sb = g["safety_burden"]

    out = pd.DataFrame(index=bc.index)

    # 1. Core Demographics & Disease Biology (compact)
    for c in [
        "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEINITDAY", "log_days_since_diag",
        "META", "LOC", "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
        "meta_site_count", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "HISTGRAD",
        "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "therapy_count",
    ]:
        if c in bc.columns:
            out[c] = bc[c]

    # Key clinical interaction: liver met (METALOC4) x young age / grade
    out["liver_x_n_sites"] = out["METALOC4"].fillna(0) * out["meta_site_count"].fillna(0)
    out["bone_only"] = ((out["METALOC2"] == 1) & (out["meta_site_count"] == 1)).astype(np.float64)
    out["er_pr_both_pos"] = ((out["RECSTATUS2"] == 1) & (out["RECSTATUS3"] == 1)).astype(np.float64)

    # 2. Prior Therapy & Treatment-Free Interval (the #1 strongest signal!)
    for c in [
        "pm_has_any", "pm_n_lines", "pm_n_unique_drugs", "pm_n_unique_sets",
        "pm_last_end_day", "pm_log_days_since_last_end", "pm_log_total_dur", "pm_end_after_0",
        "pm_best_resp_min", "pm_drug_1", "pm_drug_2", "pm_drug_3", "pm_drug_4", "pm_drug_5",
        "pm_set_1", "pm_set_2", "pm_set_3", "pm_reas_1", "pm_reas_2",
        "dfi_init_to_pm_end", "dfi_init_to_pm_start",
        "pr_has_any", "pr_n", "pr_last_end_day", "pr_log_days_since_last", "pr_total_dur",
        "pr_set_1", "pr_set_2", "pr_set_3", "dfi_init_to_pr_end",
        "ps_has_any", "ps_n", "ps_last_day", "ps_log_days_since_last",
        "ps_residis_0", "ps_residis_1", "dfi_init_to_ps_last",
        "prior_total_modalities",
    ]:
        if c in pt.columns:
            out[c] = pt[c]

    # Innovative cross-table summary: most recent prior intervention (med/rad/sur)
    rec_days = pd.DataFrame({
        "pm": pt["pm_last_end_day"] if "pm_last_end_day" in pt.columns else np.nan,
        "pr": pt["pr_last_end_day"] if "pr_last_end_day" in pt.columns else np.nan,
        "ps": pt["ps_last_day"] if "ps_last_day" in pt.columns else np.nan,
    }, index=bc.index)
    out["prior_most_recent_day"] = rec_days.max(axis=1)
    out["prior_earliest_day"] = rec_days.min(axis=1)
    out["log_days_since_any_prior"] = np.log1p(np.clip(-out["prior_most_recent_day"], 0, None))
    # Treatment-free interval relative to initial diagnosis (ratio: fraction of disease history post-last-treatment)
    diag_dur = np.clip(-bc["STAGEINITDAY"], 1.0, None)
    tfi = np.clip(-out["prior_most_recent_day"], 0.0, None)
    out["tfi_over_diag_dur"] = tfi / diag_dur
    out["tfi_minus_diag_log"] = np.log1p(tfi) - np.log1p(diag_dur)

    # 3. ECOG Trajectory (the #2 strongest signal!)
    for c in [
        "ecog_ECOG_first", "ecog_ECOG_last", "ecog_ECOG_mean", "ecog_ECOG_max",
        "ecog_ECOG_delta", "ecog_ECOG_slope", "ecog_worsened", "ecog_ever_ge2", "ecog_ever_ge1",
    ]:
        if c in ec.columns:
            out[c] = ec[c]

    # 4. Compact Vitals (Weight loss, BMI, HR, Shock Index, BP — no noisy raw min/max/std explosion!)
    vs_keep = [
        "vs_WEIGHT_pct_chg", "vs_WEIGHT_slope", "vs_weight_loss_5pct",
        "vs_BMI_first", "vs_BMI_last", "vs_BMI_delta",
        "vs_HRTRATE_first", "vs_HRTRATE_last", "vs_HRTRATE_delta",
        "vs_SYSBP_first", "vs_SYSBP_last", "vs_SYSBP_delta",
        "vs_DIABP_first", "vs_DIABP_last",
        "vs_PP_first", "vs_PP_last",
        "vs_SHOCK_IDX_first", "vs_SHOCK_IDX_last", "vs_SHOCK_IDX_delta",
    ]
    for c in vs_keep:
        if c in vs.columns:
            out[c] = vs[c]

    # 5. Compact QoL (sign-aligned symptom vs function composites + key deltas!)
    qs_keep = [
        "qs_func_first", "qs_func_last", "qs_func_delta",
        "qs_symp_first", "qs_symp_last", "qs_symp_delta",
        "qs_risk_idx_first", "qs_risk_idx_last", "qs_risk_idx_delta",
    ]
    for c in qs_keep:
        if c in qs.columns:
            out[c] = qs[c]

    # 6. Compact Safe ECG (Fridericia-recovered QTcF + ECG HR — NO QRS/PR!)
    ecg_keep = [
        "ecg_QTCF_REC_first", "ecg_QTCF_REC_last", "ecg_QTCF_REC_delta",
        "ecg_EGHEARTRAT_first", "ecg_EGHEARTRAT_last",
        "ecg_qtcf_ever_ge450", "ecg_qtcf_ever_ge480",
    ]
    for c in ecg_keep:
        if c in ecg.columns:
            out[c] = ecg[c]

    # 7. Compact Safety & Comorbidity Burden (NO rare HLG/SOC!)
    sb_keep = [
        "ae_rib_1", "ae_rib_2", "ae_rib_any",
        "log_SAECOUNT", "log_CTCCOUNT", "log_MHCOUNT", "log_CMCOUNT",
        "has_sae", "has_ctc", "log_total_ae_cnt",
    ]
    for c in sb_keep:
        if c in sb.columns:
            out[c] = sb[c]

    return out, g


def eval_curated(X_df, t, e, splits, l2=0.5):
    X = X_df.values.astype(np.float64)
    sc = []
    for tr_idx, va_idx in splits:
        m = RidgeCox(l2=l2).fit(X[tr_idx], t[tr_idx], e[tr_idx])
        sc.append(concordance_index(t[va_idx], m.predict_risk(X[va_idx]), e[va_idx]))
    return np.array(sc)


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    cur, g = build_curated_features(tr, sides)
    print(f"Curated feature set shape: {cur.shape}")

    # Reference: Phase 3 baseline best (base_clinical, l2=0.05)
    ref = eval_curated(g["base_clinical"], t, e, splits, l2=0.05)
    print("\n=== REFERENCE ===")
    print(summarize_scores("BASE (base_clinical, l2=0.05)", ref))

    # Sub-group progressive ablation inside curated
    bc_cols = [c for c in cur.columns if c in g["base_clinical"].columns or c in ("liver_x_n_sites","bone_only","er_pr_both_pos")]
    pt_cols = [c for c in cur.columns if c.startswith(("pm_","pr_","ps_","dfi_","prior_","log_days_since_any","tfi_"))]
    ec_cols = [c for c in cur.columns if c.startswith("ecog_")]
    vs_cols = [c for c in cur.columns if c.startswith("vs_")]
    qs_cols = [c for c in cur.columns if c.startswith("qs_")]
    ecg_cols = [c for c in cur.columns if c.startswith("ecg_")]
    sb_cols = [c for c in cur.columns if c in ("ae_rib_1","ae_rib_2","ae_rib_any","log_SAECOUNT","log_CTCCOUNT","log_MHCOUNT","log_CMCOUNT","has_sae","has_ctc","log_total_ae_cnt")]

    print("\n=== PROGRESSIVE COMPACT ABLATION (10x5 CV, l2=0.5) ===")
    stacks = [
        ("A: base_clin+interactions", bc_cols),
        ("B: A + prior_therapy+TFI", bc_cols + pt_cols),
        ("C: B + ecog_traj", bc_cols + pt_cols + ec_cols),
        ("D: C + vs_compact", bc_cols + pt_cols + ec_cols + vs_cols),
        ("E: D + qs_compact", bc_cols + pt_cols + ec_cols + vs_cols + qs_cols),
        ("F: E + ecg_safe_compact", bc_cols + pt_cols + ec_cols + vs_cols + qs_cols + ecg_cols),
        ("G: F + safety_burden", bc_cols + pt_cols + ec_cols + vs_cols + qs_cols + ecg_cols + sb_cols),
        ("H: C + qs_compact", bc_cols + pt_cols + ec_cols + qs_cols),
        ("I: C + vs_compact", bc_cols + pt_cols + ec_cols + vs_cols),
        ("J: C + safety_burden", bc_cols + pt_cols + ec_cols + sb_cols),
        ("K: C + ecg_safe_compact", bc_cols + pt_cols + ec_cols + ecg_cols),
    ]
    best_sc = None
    best_name = None
    for name, cols in stacks:
        sc = eval_curated(cur[cols], t, e, splits, l2=0.5)
        print(summarize_scores(name, sc, ref))
        if best_sc is None or sc.mean() > best_sc.mean():
            best_sc = sc
            best_name = name

    print(f"\nBest stack at l2=0.5: {best_name} ({best_sc.mean():.5f})")
    print("\n=== L2 SWEEP ON FULL CURATED (G) & C+QS+VS+SB ===")
    for label, cols in [("G (full curated)", cur.columns.tolist()), ("C+qs+sb", bc_cols+pt_cols+ec_cols+qs_cols+sb_cols), ("C+qs+vs+sb", bc_cols+pt_cols+ec_cols+qs_cols+vs_cols+sb_cols), ("H (C+qs)", bc_cols+pt_cols+ec_cols+qs_cols)]:
        for l2 in [0.1, 0.3, 0.7, 1.5, 3.0]:
            sc = eval_curated(cur[cols], t, e, splits, l2=l2)
            print(summarize_scores(f"{label} l2={l2}", sc, ref))


if __name__ == "__main__":
    main()
