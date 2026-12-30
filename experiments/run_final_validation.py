from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import (
    load_raw_data, concordance_index, RidgeCox,
    make_cv_splits, apply_stress_mask, summarize_scores
)
from surgical_features import build_curated_features
from run_models_and_ensemble import (
    ElasticNetCox, GradientBoostedCox, WeibullAFT, MartingaleExtraTrees
)


def fit_predict_bagged_gbdt(Xtr, ttr, etr, Xva, n_seeds=5, n_est=120, lr=0.03, depth=2, min_leaf=25, subsample=0.75, colsample=0.45, base_seed=42):
    p = np.zeros(len(Xva), dtype=np.float64)
    for s in range(n_seeds):
        m = GradientBoostedCox(
            n_estimators=n_est, learning_rate=lr, max_depth=depth,
            min_samples_leaf=min_leaf, subsample=subsample, colsample=colsample,
            seed=base_seed + 1000 * s
        ).fit(Xtr, ttr, etr)
        p += m.predict_risk(Xva) / n_seeds
    return p


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    ids = tr["USUBJID"].values
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    cur, g = build_curated_features(tr, sides)
    bc_cols = [c for c in cur.columns if c in g["base_clinical"].columns or c in ("liver_x_n_sites","bone_only","er_pr_both_pos")]
    pt_cols = [c for c in cur.columns if c.startswith(("pm_","pr_","ps_","dfi_","prior_","log_days_since_any","tfi_"))]
    ec_cols = [c for c in cur.columns if c.startswith("ecog_")]
    qs_cols = [c for c in cur.columns if c.startswith("qs_")]
    sb_cols = [c for c in cur.columns if c in ("ae_rib_1","ae_rib_2","ae_rib_any","log_SAECOUNT","log_CTCCOUNT","log_MHCOUNT","log_CMCOUNT","has_sae","has_ctc","log_total_ae_cnt")]

    core_cols = bc_cols + pt_cols + ec_cols + qs_cols + sb_cols
    core_no_qs_cols = bc_cols + pt_cols + ec_cols + sb_cols
    full_cols = cur.columns.tolist()
    soc_df = g["safety_soc"]
    full_soc_df = pd.concat([cur, soc_df], axis=1)

    X_base = g["base_clinical"].values.astype(np.float64)
    X_core = cur[core_cols].values.astype(np.float64)
    X_core_no_qs = cur[core_no_qs_cols].values.astype(np.float64)
    X_full = cur[full_cols].values.astype(np.float64)
    X_full_soc = full_soc_df.values.astype(np.float64)

    n_folds = len(splits)

    # 1. Final 50-fold CV check of bagged GBDT Cox + Pick A (ENS_FINAL) vs Pick B (SHIFT_ROBUST)
    base_sc = np.zeros(n_folds)
    p_ridge = []
    p_enet = []
    p_gbdt_full = []
    p_gbdt_soc = []
    p_aft = []
    p_et = []
    coef_accum = np.zeros(len(full_cols))
    coef_sel = np.zeros(len(full_cols))

    s_ridge = np.zeros(n_folds)
    s_enet = np.zeros(n_folds)
    s_gbdt_f = np.zeros(n_folds)
    s_gbdt_s = np.zeros(n_folds)
    s_aft = np.zeros(n_folds)
    s_et = np.zeros(n_folds)
    s_pick_b = np.zeros(n_folds)
    s_pick_a = np.zeros(n_folds)
    s_pick_a_no_soc = np.zeros(n_folds)

    for fi, (tr_idx, va_idx) in enumerate(splits):
        # Baseline
        mb = RidgeCox(l2=0.05).fit(X_base[tr_idx], t[tr_idx], e[tr_idx])
        base_sc[fi] = concordance_index(t[va_idx], mb.predict_risk(X_base[va_idx]), e[va_idx])

        # RidgeCox Core+QS
        m1 = RidgeCox(l2=0.7).fit(X_core[tr_idx], t[tr_idx], e[tr_idx])
        pr = m1.predict_risk(X_core[va_idx])
        p_ridge.append(pr)
        s_ridge[fi] = concordance_index(t[va_idx], pr, e[va_idx])

        # ElasticNetCox Full (123 shift-safe features)
        m2 = ElasticNetCox(l1=0.035, l2=0.5).fit(X_full[tr_idx], t[tr_idx], e[tr_idx])
        pe = m2.predict_risk(X_full[va_idx])
        p_enet.append(pe)
        s_enet[fi] = concordance_index(t[va_idx], pe, e[va_idx])
        # Track coefficient stability across folds
        beta_full = np.zeros(len(full_cols))
        nz_mask = np.zeros(len(full_cols), dtype=bool)
        kept_idx = np.where(m2.keep_)[0][m2.nz_]
        beta_full[kept_idx] = m2.beta_
        coef_accum += beta_full / n_folds
        coef_sel += (np.abs(beta_full) > 0.02) / n_folds

        # Bagged GBDT Cox Full (3 seeds per fold for speed/variance balance)
        pgf = fit_predict_bagged_gbdt(
            X_full[tr_idx], t[tr_idx], e[tr_idx], X_full[va_idx],
            n_seeds=3, n_est=110, lr=0.03, depth=2, min_leaf=25, subsample=0.75, colsample=0.45, base_seed=42 + fi
        )
        p_gbdt_full.append(pgf)
        s_gbdt_f[fi] = concordance_index(t[va_idx], pgf, e[va_idx])

        # Bagged GBDT Cox Full+SOC (rare filter inside train fold ONLY!)
        keep_soc = np.nansum(X_full_soc[tr_idx] != 0, axis=0) >= 20
        pgs = fit_predict_bagged_gbdt(
            X_full_soc[tr_idx][:, keep_soc], t[tr_idx], e[tr_idx], X_full_soc[va_idx][:, keep_soc],
            n_seeds=3, n_est=120, lr=0.03, depth=2, min_leaf=25, subsample=0.75, colsample=0.40, base_seed=542 + fi
        )
        p_gbdt_soc.append(pgs)
        s_gbdt_s[fi] = concordance_index(t[va_idx], pgs, e[va_idx])

        # Weibull AFT Core+QS
        m4 = WeibullAFT(l2=0.7).fit(X_core[tr_idx], t[tr_idx], e[tr_idx])
        pa = m4.predict_risk(X_core[va_idx])
        p_aft.append(pa)
        s_aft[fi] = concordance_index(t[va_idx], pa, e[va_idx])

        # Martingale ExtraTrees Full
        m5 = MartingaleExtraTrees(n_estimators=250, max_depth=6, min_samples_leaf=18, seed=42 + fi).fit(X_full[tr_idx], t[tr_idx], e[tr_idx])
        pet = m5.predict_risk(X_full[va_idx])
        p_et.append(pet)
        s_et[fi] = concordance_index(t[va_idx], pet, e[va_idx])

        # Rank normalize within fold (mirrors per-STUDYTYPE rank averaging!)
        n_v = len(va_idx)
        rk = lambda a: rankdata(a) / n_v
        pb = 0.5 * rk(pr) + 0.5 * rk(pe)
        pa_ens = (rk(pr) + rk(pe) + rk(pgf) + rk(pgs) + rk(pa) + rk(pet)) / 6.0
        pa_nosoc = (rk(pr) + rk(pe) + rk(pgf) + rk(pa) + rk(pet)) / 5.0
        s_pick_b[fi] = concordance_index(t[va_idx], pb, e[va_idx])
        s_pick_a[fi] = concordance_index(t[va_idx], pa_ens, e[va_idx])
        s_pick_a_no_soc[fi] = concordance_index(t[va_idx], pa_nosoc, e[va_idx])

    print("=== FINAL 50-FOLD REPEATED STRATIFIED CV ===")
    print(summarize_scores("BASE (base_clinical)", base_sc))
    print(summarize_scores("RidgeCox (Core+QS)", s_ridge, base_sc))
    print(summarize_scores("ElasticNetCox (Full 123f)", s_enet, base_sc))
    print(summarize_scores("Bagged GBDT Cox (Full)", s_gbdt_f, base_sc))
    print(summarize_scores("Bagged GBDT Cox (Full+SOC)", s_gbdt_s, base_sc))
    print(summarize_scores("Weibull AFT (Core+QS)", s_aft, base_sc))
    print(summarize_scores("Martingale ExtraTrees (Full)", s_et, base_sc))
    print("-" * 92)
    print(summarize_scores("PICK B: Shift-Robust (R+EN)", s_pick_b, base_sc))
    print(summarize_scores("PICK A-: Ens No-SOC (5-mod)", s_pick_a_no_soc, base_sc))
    print(summarize_scores("PICK A: Final Ens (6-mod)", s_pick_a, base_sc))

    # Top stable predictors (Phase 8 interpretability)
    print("\n=== TOP 20 STABLE PREDICTORS (ElasticNetCox mean std coef across 50 folds) ===")
    imp = pd.DataFrame({"feature": full_cols, "mean_coef": coef_accum, "abs_coef": np.abs(coef_accum), "sel_freq": coef_sel})
    imp = imp.sort_values("abs_coef", ascending=False).head(20)
    for _, row in imp.iterrows():
        direction = "HIGHER RISK" if row["mean_coef"] > 0 else "LOWER RISK "
        print(f"  {row['feature']:30s} | coef={row['mean_coef']:+.4f} ({direction}) | |c|>0.02 in {row['sel_freq']*100:5.1f}% folds")

    # Domain-shift stress tests on Pick A & Pick B (10 folds)
    print("\n=== PHASE 7: DOMAIN-SHIFT STRESS TESTS (Pick A vs Pick B, 10 folds) ===")
    st_splits = splits[:10]
    for mode in ["mask_ecg_qrs_pr", "thin_visits", "hide_history"]:
        st_sides = apply_stress_mask(sides, ids, mode, seed=777)
        st_cur, _ = build_curated_features(tr, st_sides)
        X_core_s = st_cur[core_cols].values.astype(np.float64)
        X_full_s = st_cur[full_cols].values.astype(np.float64)
        cc_a, cs_a, cc_b, cs_b = [], [], [], []
        for fi, (tr_idx, va_idx) in enumerate(st_splits):
            m1 = RidgeCox(l2=0.7).fit(X_core[tr_idx], t[tr_idx], e[tr_idx])
            m2 = ElasticNetCox(l1=0.035, l2=0.5).fit(X_full[tr_idx], t[tr_idx], e[tr_idx])
            m4 = WeibullAFT(l2=0.7).fit(X_core[tr_idx], t[tr_idx], e[tr_idx])
            m5 = MartingaleExtraTrees(n_estimators=200, max_depth=6, min_samples_leaf=18, seed=42 + fi).fit(X_full[tr_idx], t[tr_idx], e[tr_idx])
            n_v = len(va_idx)
            rk = lambda a: rankdata(a) / n_v
            # Clean
            pgf_c = fit_predict_bagged_gbdt(X_full[tr_idx], t[tr_idx], e[tr_idx], X_full[va_idx], n_seeds=3, n_est=110, lr=0.03, depth=2, min_leaf=25, subsample=0.75, colsample=0.45, base_seed=42 + fi)
            pb_c = 0.5 * rk(m1.predict_risk(X_core[va_idx])) + 0.5 * rk(m2.predict_risk(X_full[va_idx]))
            pa_c = (rk(m1.predict_risk(X_core[va_idx])) + rk(m2.predict_risk(X_full[va_idx])) + rk(pgf_c) + rk(m4.predict_risk(X_core[va_idx])) + rk(m5.predict_risk(X_full[va_idx]))) / 5.0
            # Stressed
            pgf_s = fit_predict_bagged_gbdt(X_full[tr_idx], t[tr_idx], e[tr_idx], X_full_s[va_idx], n_seeds=3, n_est=110, lr=0.03, depth=2, min_leaf=25, subsample=0.75, colsample=0.45, base_seed=42 + fi)
            pb_s = 0.5 * rk(m1.predict_risk(X_core_s[va_idx])) + 0.5 * rk(m2.predict_risk(X_full_s[va_idx]))
            pa_s = (rk(m1.predict_risk(X_core_s[va_idx])) + rk(m2.predict_risk(X_full_s[va_idx])) + rk(pgf_s) + rk(m4.predict_risk(X_core_s[va_idx])) + rk(m5.predict_risk(X_full_s[va_idx]))) / 5.0
            cc_b.append(concordance_index(t[va_idx], pb_c, e[va_idx]))
            cs_b.append(concordance_index(t[va_idx], pb_s, e[va_idx]))
            cc_a.append(concordance_index(t[va_idx], pa_c, e[va_idx]))
            cs_a.append(concordance_index(t[va_idx], pa_s, e[va_idx]))
        print(f"  [{mode:16s}] Pick B (Shift-Robust) | clean={np.mean(cc_b):.5f} -> stress={np.mean(cs_b):.5f} (Δ={np.mean(cs_b)-np.mean(cc_b):+.5f})")
        print(f"  [{mode:16s}] Pick A (5-mod Ens)    | clean={np.mean(cc_a):.5f} -> stress={np.mean(cs_a):.5f} (Δ={np.mean(cs_a)-np.mean(cc_a):+.5f})")

    # S4: Therapy subgroup shift (train on one therapy arm, eval on the other!)
    print("\n=== S4: TREATMENT-PROFILE DOMAIN SHIFT (Cross-Arm Evaluation) ===")
    t1_mask = (tr["THERAPY1"] == 1).values
    t2_mask = (tr["THERAPY2"] == 1).values & ~t1_mask
    for lbl, tr_m, va_m in [("Train THERAPY2 -> Eval THERAPY1", t2_mask, t1_mask), ("Train THERAPY1 -> Eval THERAPY2", t1_mask, t2_mask)]:
        m1 = RidgeCox(l2=0.7).fit(X_core[tr_m], t[tr_m], e[tr_m])
        m2 = ElasticNetCox(l1=0.035, l2=0.5).fit(X_full[tr_m], t[tr_m], e[tr_m])
        pgf = fit_predict_bagged_gbdt(X_full[tr_m], t[tr_m], e[tr_m], X_full[va_m], n_seeds=3, n_est=110, lr=0.03, depth=2, min_leaf=25, subsample=0.75, colsample=0.45, base_seed=42)
        m4 = WeibullAFT(l2=0.7).fit(X_core[tr_m], t[tr_m], e[tr_m])
        m5 = MartingaleExtraTrees(n_estimators=250, max_depth=6, min_samples_leaf=18, seed=42).fit(X_full[tr_m], t[tr_m], e[tr_m])
        rk = lambda a: rankdata(a) / len(a)
        pb = 0.5 * rk(m1.predict_risk(X_core[va_m])) + 0.5 * rk(m2.predict_risk(X_full[va_m]))
        pa = (rk(m1.predict_risk(X_core[va_m])) + rk(m2.predict_risk(X_full[va_m])) + rk(pgf) + rk(m4.predict_risk(X_core[va_m])) + rk(m5.predict_risk(X_full[va_m]))) / 5.0
        print(f"  {lbl:34s} (n_tr={tr_m.sum():3d}, n_va={va_m.sum():3d}) | Pick B={concordance_index(t[va_m], pb, e[va_m]):.4f} | Pick A={concordance_index(t[va_m], pa, e[va_m]):.4f}")


if __name__ == "__main__":
    main()
