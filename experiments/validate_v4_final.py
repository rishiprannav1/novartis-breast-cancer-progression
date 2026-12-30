from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, RidgeCox, make_cv_splits, summarize_scores
from hunt_v4 import build_v4_features
from run_models_and_ensemble import ElasticNetCox, GradientBoostedCox, WeibullAFT, MartingaleExtraTrees
from tune_v3 import SmoothRankCox


def get_trial_invariant_cols(all_cols):
    """
    Strictly select features whose clinical & biological meaning is invariant
    between interventional clinical trials (STUDYTYPE=1) and observational registries (STUDYTYPE=2).
    Drops ALL AE/SAE/CTC/MH/CM counts, SOC/HLG/ATC codes, AEACNRIB, THERAPY*, and missingness quirks.
    """
    drop_substrings = (
        "SAE", "CTC", "MHCOUNT", "MHSOC", "MHHLG", "CMCOUNT", "CMATC", "cm_plus_mh",
        "ae_rib", "has_sae", "has_ctc", "has_any_ae", "total_ae", "sae_share",
        "THERAPY", "therapy_", "RECSTATUS1_isna", "RECSTATUS2_isna", "RECSTATUS3_isna",
        "n_active_", "QRSINTERV", "PRINTERV", "ecg_qp_",
        "ETHNIC", "STAGEBSL",
    )
    return [c for c in all_cols if not any(ds in c for ds in drop_substrings)]


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    v4, g = build_v4_features(tr, sides)
    v4_soc = pd.concat([v4, g["safety_soc"]], axis=1)
    v4_soc = v4_soc.loc[:, ~v4_soc.columns.duplicated()]

    trial_cols = get_trial_invariant_cols(v4.columns.tolist())
    print(f"V4 Registry cols={v4.shape[1]}, V4+SOC={v4_soc.shape[1]}, Trial-Invariant cols={len(trial_cols)}")

    X_v4 = v4.values.astype(np.float64)
    X_v4s = v4_soc.values.astype(np.float64)
    X_tr_inv = v4[trial_cols].values.astype(np.float64)
    n = len(splits)

    # 1. Exact 50-fold CV for Registry V4_EXACT_ENS & Trial-Invariant Pipeline
    s_en, s_rk, s_aft, s_gb, s_gbs, s_et = [np.zeros(n) for _ in range(6)]
    s_reg_ens = np.zeros(n)
    s_trial_ens = np.zeros(n)
    s_trial_en = np.zeros(n)

    for fi, (tr_idx, va_idx) in enumerate(splits):
        # Registry V4 exact survival models
        p_en = ElasticNetCox(l1=0.10, l2=0.5).fit(X_v4[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v4[va_idx])
        p_rk = SmoothRankCox(l1=0.07, l2=0.5, temp=0.5, max_pairs=7500, seed=42 + fi).fit(X_v4[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v4[va_idx])
        p_aft = WeibullAFT(l2=2.5).fit(X_v4[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v4[va_idx])
        p_gb = np.mean([
            GradientBoostedCox(n_estimators=150, learning_rate=0.025, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.35, seed=42 + fi + 1000 * s)
            .fit(X_v4[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v4[va_idx]) for s in range(3)
        ], axis=0)
        k = np.nansum(X_v4s[tr_idx] != 0, axis=0) >= 20
        p_gbs = np.mean([
            GradientBoostedCox(n_estimators=150, learning_rate=0.025, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.35, seed=542 + fi + 1000 * s)
            .fit(X_v4s[tr_idx][:, k], t[tr_idx], e[tr_idx]).predict_risk(X_v4s[va_idx][:, k]) for s in range(3)
        ], axis=0)
        p_et = MartingaleExtraTrees(n_estimators=250, max_depth=6, min_samples_leaf=18, seed=42 + fi).fit(X_v4[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_v4[va_idx])

        nv = float(len(va_idx))
        rk = lambda a: rankdata(a) / nv
        p_reg = 0.28 * rk(p_en) + 0.18 * rk(p_rk) + 0.10 * rk(p_aft) + 0.18 * rk(p_gb) + 0.18 * rk(p_gbs) + 0.08 * rk(p_et)
        s_en[fi] = concordance_index(t[va_idx], p_en, e[va_idx])
        s_rk[fi] = concordance_index(t[va_idx], p_rk, e[va_idx])
        s_aft[fi] = concordance_index(t[va_idx], p_aft, e[va_idx])
        s_gb[fi] = concordance_index(t[va_idx], p_gb, e[va_idx])
        s_gbs[fi] = concordance_index(t[va_idx], p_gbs, e[va_idx])
        s_et[fi] = concordance_index(t[va_idx], p_et, e[va_idx])
        s_reg_ens[fi] = concordance_index(t[va_idx], p_reg, e[va_idx])

        # Trial-Invariant Pipeline (strictly NO AE/CM/MH/SOC/THERAPY/isna quirks!)
        pt_en = ElasticNetCox(l1=0.10, l2=0.5).fit(X_tr_inv[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_tr_inv[va_idx])
        pt_rk = SmoothRankCox(l1=0.07, l2=0.5, temp=0.5, max_pairs=7500, seed=42 + fi).fit(X_tr_inv[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_tr_inv[va_idx])
        pt_aft = WeibullAFT(l2=2.5).fit(X_tr_inv[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_tr_inv[va_idx])
        pt_gb = np.mean([
            GradientBoostedCox(n_estimators=130, learning_rate=0.025, max_depth=2, min_samples_leaf=25, subsample=0.75, colsample=0.40, seed=42 + fi + 1000 * s)
            .fit(X_tr_inv[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(X_tr_inv[va_idx]) for s in range(3)
        ], axis=0)
        p_tri = 0.30 * rk(pt_en) + 0.25 * rk(pt_rk) + 0.15 * rk(pt_aft) + 0.30 * rk(pt_gb)
        s_trial_en[fi] = concordance_index(t[va_idx], pt_en, e[va_idx])
        s_trial_ens[fi] = concordance_index(t[va_idx], p_tri, e[va_idx])

    print("\n=== V4 EXACT-SURVIVAL FINAL CV (50 FOLDS) ===")
    print(summarize_scores("V4 ENet (l1=.10, l2=.5)", s_en))
    print(summarize_scores("V4 RankCox (l1=.07, l2=.5)", s_rk, s_en))
    print(summarize_scores("V4 WeibullAFT (l2=2.5)", s_aft, s_en))
    print(summarize_scores("V4 Bagged GBDT Cox (3s)", s_gb, s_en))
    print(summarize_scores("V4+SOC Bagged GBDT (3s)", s_gbs, s_en))
    print(summarize_scores("V4 Martingale ET", s_et, s_en))
    print("-" * 92)
    print(summarize_scores("REGISTRY V4_EXACT_ENS (6-mod)", s_reg_ens, s_en))
    print(summarize_scores("TRIAL-INVARIANT ENet", s_trial_en, s_en))
    print(summarize_scores("TRIAL-INVARIANT ENS (4-mod)", s_trial_ens, s_en))

    # Simulated STUDYTYPE=1 protocol shift: randomize AE/CM/MH/SOC/THERAPY quirks on val fold!
    print("\n=== SIMULATED STUDYTYPE=1 PROTOCOL-SHIFT STRESS TEST (10 folds) ===")
    rng = np.random.default_rng(99)
    reg_clean, reg_shift, tri_shift = [], [], []
    quirk_mask = np.array([c not in set(trial_cols) for c in v4.columns])
    for fi, (tr_idx, va_idx) in enumerate(splits[:10]):
        Xva_sh = X_v4[va_idx].copy()
        # Simulate clinical trial AE/CM/MH/THERAPY distribution shift (shift + noise on quirk cols)
        for j in np.where(quirk_mask)[0]:
            col_tr = X_v4[tr_idx, j]
            std = np.nanstd(col_tr)
            if np.isfinite(std) and std > 1e-8:
                Xva_sh[:, j] = col_tr.mean() + 2.0 * std + rng.normal(0, 1.5 * std, size=len(va_idx))
        m_reg = ElasticNetCox(l1=0.10, l2=0.5).fit(X_v4[tr_idx], t[tr_idx], e[tr_idx])
        m_tri = ElasticNetCox(l1=0.10, l2=0.5).fit(X_tr_inv[tr_idx], t[tr_idx], e[tr_idx])
        reg_clean.append(concordance_index(t[va_idx], m_reg.predict_risk(X_v4[va_idx]), e[va_idx]))
        reg_shift.append(concordance_index(t[va_idx], m_reg.predict_risk(Xva_sh), e[va_idx]))
        tri_shift.append(concordance_index(t[va_idx], m_tri.predict_risk(X_tr_inv[va_idx]), e[va_idx]))
    print(f"  Registry model (clean)           : {np.mean(reg_clean):.5f}")
    print(f"  Registry model (protocol shifted): {np.mean(reg_shift):.5f} (DROP = {np.mean(reg_shift)-np.mean(reg_clean):+.5f}!!)")
    print(f"  Trial-Invariant model (shifted)  : {np.mean(tri_shift):.5f} (GAIN vs shifted Registry = {np.mean(tri_shift)-np.mean(reg_shift):+.5f}!!)")


if __name__ == "__main__":
    main()
