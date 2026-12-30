from pathlib import Path
import os
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

SRC_DIR = str(Path(__file__).resolve().parent)
SCRATCH = SRC_DIR
sys.path.insert(0, SCRATCH)
from pipeline_core import load_raw_data, RidgeCox, DATA_DIR
from surgical_features import build_curated_features
from run_models_and_ensemble import (
    ElasticNetCox, GradientBoostedCox, WeibullAFT, MartingaleExtraTrees
)


def rank_within_study(preds, studytype):
    """Compute within-STUDYTYPE fractional rank in (0, 1]. Higher = higher risk."""
    out = np.zeros(len(preds), dtype=np.float64)
    st = np.asarray(studytype)
    for s in np.unique(st[~pd.isna(st)]):
        m = (st == s)
        vals = preds[m]
        if len(vals) <= 1:
            out[m] = 0.5
        else:
            out[m] = rankdata(vals, method="average") / float(len(vals))
    # Fallback for any NaN studytype
    miss = pd.isna(st)
    if miss.any():
        out[miss] = rankdata(preds[miss], method="average") / float(miss.sum())
    return out


def main():
    tr, tr_sides = load_raw_data(DATA_DIR, split="train")
    te, te_sides = load_raw_data(DATA_DIR, split="test")
    sample = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))

    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    te_st = te["STUDYTYPE"].values if "STUDYTYPE" in te.columns else np.full(len(te), 2)

    cur_tr, g_tr = build_curated_features(tr, tr_sides)
    cur_te, g_te = build_curated_features(te, te_sides)

    # Align test columns strictly to train columns
    cur_te = cur_te.reindex(columns=cur_tr.columns, fill_value=np.nan)
    soc_tr = g_tr["safety_soc"]
    soc_te = g_te["safety_soc"].reindex(columns=soc_tr.columns, fill_value=0.0)

    bc_cols = [c for c in cur_tr.columns if c in g_tr["base_clinical"].columns or c in ("liver_x_n_sites","bone_only","er_pr_both_pos")]
    pt_cols = [c for c in cur_tr.columns if c.startswith(("pm_","pr_","ps_","dfi_","prior_","log_days_since_any","tfi_"))]
    ec_cols = [c for c in cur_tr.columns if c.startswith("ecog_")]
    qs_cols = [c for c in cur_tr.columns if c.startswith("qs_")]
    sb_cols = [c for c in cur_tr.columns if c in ("ae_rib_1","ae_rib_2","ae_rib_any","log_SAECOUNT","log_CTCCOUNT","log_MHCOUNT","log_CMCOUNT","has_sae","has_ctc","log_total_ae_cnt")]

    core_cols = bc_cols + pt_cols + ec_cols + qs_cols + sb_cols
    full_cols = cur_tr.columns.tolist()

    X_core_tr = cur_tr[core_cols].values.astype(np.float64)
    X_core_te = cur_te[core_cols].values.astype(np.float64)
    X_full_tr = cur_tr[full_cols].values.astype(np.float64)
    X_full_te = cur_te[full_cols].values.astype(np.float64)

    fs_tr = pd.concat([cur_tr, soc_tr], axis=1).values.astype(np.float64)
    fs_te = pd.concat([cur_te, soc_te], axis=1).values.astype(np.float64)
    keep_soc = np.nansum(fs_tr != 0, axis=0) >= 20
    X_fs_tr = fs_tr[:, keep_soc]
    X_fs_te = fs_te[:, keep_soc]

    # Fit 6 diverse models on full train
    p_ridge = RidgeCox(l2=0.7).fit(X_core_tr, t, e).predict_risk(X_core_te)
    p_enet = ElasticNetCox(l1=0.035, l2=0.5).fit(X_full_tr, t, e).predict_risk(X_full_te)
    p_aft = WeibullAFT(l2=0.7).fit(X_core_tr, t, e).predict_risk(X_core_te)

    # 5-seed bagged GBDT Cox (Full & Full+SOC)
    p_gbdt_f = np.mean([
        GradientBoostedCox(n_estimators=110, learning_rate=0.03, max_depth=2, min_samples_leaf=25,
                           subsample=0.75, colsample=0.45, seed=42 + 1000 * s)
        .fit(X_full_tr, t, e).predict_risk(X_full_te)
        for s in range(5)
    ], axis=0)
    p_gbdt_s = np.mean([
        GradientBoostedCox(n_estimators=120, learning_rate=0.03, max_depth=2, min_samples_leaf=25,
                           subsample=0.75, colsample=0.40, seed=542 + 1000 * s)
        .fit(X_fs_tr, t, e).predict_risk(X_fs_te)
        for s in range(5)
    ], axis=0)

    # 3-seed bagged Martingale ExtraTrees
    p_et = np.mean([
        MartingaleExtraTrees(n_estimators=300, max_depth=6, min_samples_leaf=18, seed=42 + 100 * s)
        .fit(X_full_tr, t, e).predict_risk(X_full_te)
        for s in range(3)
    ], axis=0)

    def sanitize(a):
        a = np.asarray(a, dtype=np.float64)
        return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)

    r_list_a = [rank_within_study(sanitize(p), te_st) for p in [p_ridge, p_enet, p_gbdt_f, p_gbdt_s, p_aft, p_et]]
    pred_pick_a = np.mean(r_list_a, axis=0)
    pred_pick_b = 0.5 * rank_within_study(sanitize(p_ridge), te_st) + 0.5 * rank_within_study(sanitize(p_enet), te_st)

    # Write verified Pick A (best CV ensemble) and Pick B (shift-robust)
    for label, preds, fname in [
        ("Pick A (6-Model Diverse Ensemble)", pred_pick_a, "submission.csv"),
        ("Pick B (Shift-Robust Linear Cox)", pred_pick_b, "submission_shift_robust.csv"),
    ]:
        sub = pd.DataFrame({"USUBJID": te["USUBJID"].values, "prediction": preds})
        sub = sample[["USUBJID"]].merge(sub, on="USUBJID", how="left")
        sub["prediction"] = sub["prediction"].fillna(0.5)
        assert list(sub.columns) == ["USUBJID", "prediction"]
        assert len(sub) == len(sample)
        assert np.isfinite(sub["prediction"].values).all()
        out_path = os.path.join(SCRATCH, fname)
        sub.to_csv(out_path, index=False)
        print(f"Saved {label} -> {out_path} | rows={len(sub)} | finite=True | min={sub['prediction'].min():.4f} max={sub['prediction'].max():.4f}")


if __name__ == "__main__":
    main()
