from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import (
    load_raw_data, concordance_index, RidgeCox,
    make_cv_splits, apply_stress_mask, summarize_scores
)
from features import build_feature_groups


def eval_ridge_cox(X_df, t, e, splits, l2=0.5, min_prev=0):
    """Evaluate RidgeCox on 50 CV folds; optional prevalence filter fitted inside train fold ONLY."""
    X = X_df.values.astype(np.float64)
    scores = []
    for tr_idx, va_idx in splits:
        X_tr, X_va = X[tr_idx], X[va_idx]
        if min_prev > 0:
            # Drop ultra-rare binary/non-zero columns using train fold only
            nz = np.nansum(X_tr != 0, axis=0)
            keep = nz >= min_prev
            X_tr = X_tr[:, keep]
            X_va = X_va[:, keep]
        m = RidgeCox(l2=l2).fit(X_tr, t[tr_idx], e[tr_idx])
        pred = m.predict_risk(X_va)
        scores.append(concordance_index(t[va_idx], pred, e[va_idx]))
    return np.array(scores)


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values
    e = tr["PROGRESS"].values
    ids = tr["USUBJID"].values

    print("Building feature groups...")
    groups = build_feature_groups(tr, sides)
    for k, df in groups.items():
        print(f"  {k:20s}: {df.shape[1]:3d} features")

    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=42)
    print(f"\nRunning 10x5 Repeated Stratified CV ({len(splits)} folds)...")

    # Phase 3: Baseline RidgeCox on base_clinical (quick L2 sweep inside)
    print("\n=== PHASE 3: BASELINE (base_clinical) ===")
    base_df = groups["base_clinical"]
    best_l2, best_base = None, None
    for l2 in [0.05, 0.2, 0.5, 1.0, 2.0, 5.0]:
        sc = eval_ridge_cox(base_df, t, e, splits, l2=l2)
        print(summarize_scores(f"base_clinical l2={l2}", sc))
        if best_base is None or sc.mean() > best_base.mean():
            best_base = sc
            best_l2 = l2

    # Phase 4: One-group-at-a-time additions vs baseline
    print("\n=== PHASE 4: SINGLE-GROUP ADDITIONS vs BASELINE (l2=1.0) ===")
    l2_ref = 1.0
    ref = eval_ridge_cox(base_df, t, e, splits, l2=l2_ref)
    print(summarize_scores("BASE (base_clinical)", ref))

    add_groups = [
        ("prior_therapy", 0),
        ("vs_longitudinal", 0),
        ("ecog_longitudinal", 0),
        ("ecg_safe", 0),
        ("ecg_qrs_pr", 0),
        ("qs_longitudinal", 0),
        ("safety_burden", 0),
        ("safety_soc (prev>=10)", 10),
        ("safety_soc (prev>=20)", 20),
        ("safety_hlg (prev>=20)", 20),
        ("schedule_counts", 0),
    ]
    results = {}
    for gname, mp in add_groups:
        key = gname.split(" ")[0]
        df = pd.concat([base_df, groups[key]], axis=1)
        sc = eval_ridge_cox(df, t, e, splits, l2=l2_ref, min_prev=mp)
        results[gname] = sc
        print(summarize_scores(f"+ {gname}", sc, ref))

    # Also test cumulative shift-safe stack with higher L2
    print("\n=== CUMULATIVE SHIFT-SAFE STACK ===")
    safe_keys = ["base_clinical", "prior_therapy", "vs_longitudinal", "ecog_longitudinal", "ecg_safe", "qs_longitudinal", "safety_burden"]
    safe_df = pd.concat([groups[k] for k in safe_keys], axis=1)
    for l2 in [1.0, 2.0, 5.0, 10.0]:
        sc = eval_ridge_cox(safe_df, t, e, splits, l2=l2)
        print(summarize_scores(f"SAFE_STACK l2={l2}", sc, ref))

    # Stress test SAFE_STACK + ecg_qrs_pr vs SAFE_STACK (precompute stressed feature tables once)
    print("\n=== DOMAIN-SHIFT STRESS TESTS (10 folds = 2 repeats x 5 folds) ===")
    stress_splits = splits[:10]
    for mode in ["mask_ecg_qrs_pr", "thin_visits", "hide_history"]:
        st_sides = apply_stress_mask(sides, ids, mode, seed=123)
        st_groups = build_feature_groups(tr, st_sides)

        for label, keys, l2 in [
            ("BASE", ["base_clinical"], 1.0),
            ("SAFE_STACK", safe_keys, 5.0),
            ("SAFE+QRS_PR", safe_keys + ["ecg_qrs_pr"], 5.0),
            ("SAFE+SCHED", safe_keys + ["schedule_counts"], 5.0),
        ]:
            X_clean = pd.concat([groups[k] for k in keys], axis=1).values.astype(np.float64)
            X_stress = pd.concat([st_groups[k] for k in keys], axis=1).values.astype(np.float64)
            c_clean, c_stress = [], []
            for tr_idx, va_idx in stress_splits:
                m = RidgeCox(l2=l2).fit(X_clean[tr_idx], t[tr_idx], e[tr_idx])
                c_clean.append(concordance_index(t[va_idx], m.predict_risk(X_clean[va_idx]), e[va_idx]))
                c_stress.append(concordance_index(t[va_idx], m.predict_risk(X_stress[va_idx]), e[va_idx]))
            cc, cs = np.mean(c_clean), np.mean(c_stress)
            print(f"  [{mode:16s}] {label:12s} | clean={cc:.5f} -> stress={cs:.5f} (Δ={cs-cc:+.5f})")


if __name__ == "__main__":
    main()
