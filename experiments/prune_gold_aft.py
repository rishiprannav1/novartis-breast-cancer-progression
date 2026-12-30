from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, make_cv_splits, summarize_scores
from hunt_v4 import build_v4_features
from validate_v4_final import get_trial_invariant_cols
from lab_v5_aft_breakthrough import ElasticNetLogLogisticAFT, ElasticNetLogNormalAFT, GradientBoostedLogLogisticAFT
from lab_v5_push_065 import GradientBoostedLogNormalAFT
from lab_v6_breakthrough import build_v6_features, ElasticNetStudentTAFT


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values.astype(np.float64)
    e = tr["PROGRESS"].values.astype(np.int64)
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)

    v6, v4_ti = build_v6_features(tr, sides)
    ti_cols = v4_ti.columns.tolist()
    v6_only = [c for c in v6.columns if c not in set(ti_cols)]
    n = len(splits)

    def ev_ll(cols, l1=0.05, l2=1.0, df_src=v4_ti):
        Xm = df_src[cols].values.astype(np.float64)
        sc = np.zeros(n)
        for fi, (tr_idx, va_idx) in enumerate(splits):
            p = ElasticNetLogLogisticAFT(l1=l1, l2=l2).fit(Xm[tr_idx], t[tr_idx], e[tr_idx]).predict_risk(Xm[va_idx])
            sc[fi] = concordance_index(t[va_idx], p, e[va_idx])
        return sc

    ref = ev_ll(ti_cols)
    print("=== 1. LEAVE-ONE-SUBGROUP-OUT PRUNING ON EN-LogLogAFT (223f -> GOLD CORE!) ===")
    print(summarize_scores(f"REF ALL TI ({len(ti_cols)}f)", ref))

    subgroups = {
        "age_onehots": lambda c: c.startswith("age_is_"),
        "vs_all": lambda c: c.startswith("vs_") or c.startswith("w_VS_"),
        "ecg_all": lambda c: c.startswith("ecg_") or c.startswith("w_ecg_"),
        "qs_all": lambda c: c.startswith("qs_") or c.startswith("w_QS"),
        "ecog_all": lambda c: c.startswith("ecog_") or c.startswith("w_ECOG_"),
        "windows_all": lambda c: c.startswith("w_"),
        "prior_rad": lambda c: c.startswith("pr_"),
        "prior_sur": lambda c: c.startswith("ps_"),
        "prior_med": lambda c: c.startswith("pm_") or c.startswith("dfi_"),
        "prior_all_agg": lambda c: c.startswith(("prior_", "any_", "diag_", "relapse_", "tfi_", "log_days_since_any")),
        "interactions": lambda c: "_x_" in c or c in ("bone_only", "er_pr_both_pos", "triple_neg_proxy", "hr_neg"),
        "pm_drug_onehot": lambda c: c.startswith("pm_drug_"),
        "pm_set_onehot": lambda c: c.startswith("pm_set_"),
        "pm_reas_onehot": lambda c: c.startswith("pm_reas_"),
        "pm_within_flags": lambda c: "within_" in c or "end_after_0" in c,
    }
    drops_help = []
    for gname, pred_fn in subgroups.items():
        keep = [c for c in ti_cols if not pred_fn(c)]
        if len(keep) == len(ti_cols):
            continue
        sc = ev_ll(keep)
        diff = (sc - ref).mean()
        tag = " <-- DROP HELPS!" if diff > 0.0001 else (" <-- CRITICAL!" if diff < -0.002 else "")
        print(summarize_scores(f"DROP {gname:16s} ({len(ti_cols)-len(keep):2d}f)", sc, ref) + tag)
        if diff > 0.0001:
            drops_help.append((diff, gname, pred_fn))

    print("\n=== 2. TEST ADDING SMALL V6 SUBGROUPS ONE AT A TIME TO REF (223f) ===")
    v6_groups = {
        "v6_pm_setting": lambda c: c.startswith("pm_s"),
        "v6_pm_reason": lambda c: c.startswith("pm_r"),
        "v6_pm_drug_rec": lambda c: c.startswith("pm_d") and "dur_accel" not in c and "dfi_" not in c,
        "v6_pm_recent": lambda c: c.startswith("pm_lines_") or c in ("pm_dur_accel","pm_first_dur","pm_end_res_score","pm_early_tx_90d","pm_log_gap_init_to_pm1") or c.startswith("pm_last_"),
        "v6_pr_extra": lambda c: c.startswith("pr_"),
        "v6_ps_dfi": lambda c: c.startswith(("ps_", "dfi_")),
        "v6_ewm_all": lambda c: c.startswith("ewm_"),
        "v6_ewm_ecog_ecg": lambda c: c.startswith(("ewm_ECOG","ewm_chg_ECOG","ewm_ECG","ewm_chg_ECG")),
        "v6_ewm_vs_qs": lambda c: c.startswith(("ewm_VS","ewm_chg_VS","ewm_QS","ewm_chg_QS")),
        "v6_clin_comp": lambda c: c in ("n_visceral_proxy","only_non_liver_met","high_grade_liver","er_pos_pr_pos_bone"),
    }
    adds_help = []
    for gname, pred_fn in v6_groups.items():
        add_c = [c for c in v6_only if pred_fn(c)]
        if not add_c:
            continue
        sc = ev_ll(ti_cols + add_c, df_src=v6)
        diff = (sc - ref).mean()
        tag = " <-- KEEP!!" if diff > 0.0001 else ""
        print(summarize_scores(f"ADD {gname:16s} (+{len(add_c):2d}f)", sc, ref) + tag)
        if diff > 0.0001:
            adds_help.append((diff, gname, add_c))

    # Build combined pruned + winning-V6 GOLD feature set!
    print("\n=== 3. COMBINED SURGICAL PRUNE + WINNING V6 SUBGROUPS ===")
    gold_cols = list(ti_cols)
    if drops_help:
        for _, gname, pred_fn in sorted(drops_help, reverse=True):
            gold_cols = [c for c in gold_cols if not pred_fn(c)]
    print(f"After pruning {len(drops_help)} noisy groups: {len(gold_cols)}f")
    sc_p = ev_ll(gold_cols, df_src=v6)
    print(summarize_scores("PRUNED ONLY", sc_p, ref))

    gold_plus = list(gold_cols)
    for _, gname, ac in sorted(adds_help, reverse=True):
        gold_plus += [c for c in ac if c not in gold_plus]
    print(f"After adding {len(adds_help)} winning V6 groups: {len(gold_plus)}f")
    for l1, l2 in [(0.03, 1.5), (0.04, 1.0), (0.05, 1.0), (0.07, 0.8), (0.02, 2.0)]:
        sc_g = ev_ll(gold_plus, l1=l1, l2=l2, df_src=v6)
        print(summarize_scores(f"GOLD (l1={l1:.2f}, l2={l2:.1f})", sc_g, ref))

    # Save exact gold column names to disk for V6 packaging!
    pd.Series(gold_plus).to_csv(str(Path(__file__).resolve().parent.parent / "src" / "gold_cols.csv"), index=False, header=False)
    print("Saved gold_cols.csv:", len(gold_plus), "features!")


if __name__ == "__main__":
    main()
