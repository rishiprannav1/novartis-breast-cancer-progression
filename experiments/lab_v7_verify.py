from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, make_cv_splits, summarize_scores
from lab_v5 import EfronElasticNetCox
from lab_v5_aft_breakthrough import ElasticNetLogLogisticAFT, ElasticNetLogNormalAFT, GradientBoostedLogLogisticAFT
from lab_v5_push_065 import GradientBoostedLogNormalAFT
from lab_v6_breakthrough import build_v6_features, ElasticNetStudentTAFT
from tune_v3 import SmoothRankCox


def eval_block(v6, v4_ti, pr_extra, gold_cols, t, e, seed, label):
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=seed)
    n = len(splits)
    ti223_cols = v4_ti.columns.tolist()
    ti229_cols = ti223_cols + [c for c in pr_extra if c not in ti223_cols]

    X223 = v6[ti223_cols].values.astype(np.float64)
    X229 = v6[ti229_cols].values.astype(np.float64)
    Xg = v6[gold_cols].values.astype(np.float64)

    names = [
        "V5_223_LL", "V7_229_LL", "V7_229_LL_rob", "V7_229_LN", "V7_229_ST4",
        "V7_229_GBLL", "V7_229_GBLN", "V7_229_Efron", "V7_229_Rank",
        "G137_LL", "G137_LN", "G137_ST4", "G137_Rank", "G137_Efron",
    ]
    preds = {k: [] for k in names}
    scs = {k: np.zeros(n) for k in names}

    for fi, (tr_idx, va_idx) in enumerate(splits):
        ttr, etr, tva, eva = t[tr_idx], e[tr_idx], t[va_idx], e[va_idx]
        def add(k, p):
            p = np.nan_to_num(p, nan=0.0)
            preds[k].append(p)
            scs[k][fi] = concordance_index(tva, p, eva)

        # ST1 candidate: V5 223f vs V7 229f (WITH VS/QS/ECG/windows/prior_rad + v6_pr_extra!)
        add("V5_223_LL", ElasticNetLogLogisticAFT(l1=0.05, l2=1.0).fit(X223[tr_idx], ttr, etr).predict_risk(X223[va_idx]))
        add("V7_229_LL", ElasticNetLogLogisticAFT(l1=0.05, l2=1.0).fit(X229[tr_idx], ttr, etr).predict_risk(X229[va_idx]))
        add("V7_229_LL_rob", ElasticNetLogLogisticAFT(l1=0.05, l2=1.0, use_robust=True, clip_z=4.5).fit(X229[tr_idx], ttr, etr).predict_risk(X229[va_idx]))
        add("V7_229_LN", ElasticNetLogNormalAFT(l1=0.05, l2=1.0).fit(X229[tr_idx], ttr, etr).predict_risk(X229[va_idx]))
        add("V7_229_ST4", ElasticNetStudentTAFT(nu=4.0, l1=0.05, l2=1.0).fit(X229[tr_idx], ttr, etr).predict_risk(X229[va_idx]))
        add("V7_229_Efron", EfronElasticNetCox(l1=0.09, l2=0.4).fit(X229[tr_idx], ttr, etr).predict_risk(X229[va_idx]))
        add("V7_229_Rank", SmoothRankCox(l1=0.07, l2=0.5, temp=0.5, max_pairs=7500, seed=seed + fi).fit(X229[tr_idx], ttr, etr).predict_risk(X229[va_idx]))
        add("V7_229_GBLL", np.mean([GradientBoostedLogLogisticAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=28, subsample=0.75, colsample=0.32, scale=0.85, seed=seed + fi + 1000 * s).fit(X229[tr_idx], ttr, etr).predict_risk(X229[va_idx]) for s in range(3)], axis=0))
        add("V7_229_GBLN", np.mean([GradientBoostedLogNormalAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=28, subsample=0.75, colsample=0.32, scale=0.95, seed=seed + 500 + fi + 1000 * s).fit(X229[tr_idx], ttr, etr).predict_risk(X229[va_idx]) for s in range(3)], axis=0))

        # ST2 candidate: GOLD-137f linear models!
        add("G137_LL", ElasticNetLogLogisticAFT(l1=0.04, l2=1.0).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))
        add("G137_LN", ElasticNetLogNormalAFT(l1=0.04, l2=1.0).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))
        add("G137_ST4", ElasticNetStudentTAFT(nu=4.0, l1=0.04, l2=1.0).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))
        add("G137_Rank", SmoothRankCox(l1=0.05, l2=0.5, temp=0.5, max_pairs=7500, seed=seed + fi).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))
        add("G137_Efron", EfronElasticNetCox(l1=0.06, l2=0.5).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))

    ref = scs["V5_223_LL"]
    print(f"\n================ {label} (seed={seed}, 50 folds) ================")
    for k in names:
        print(summarize_scores(k, scs[k], None if k == "V5_223_LL" else ref))

    def ens(lbl, lin_keys, lin_w, tree_keys, tree_w, lin_frac=0.60):
        lin_w = np.asarray(lin_w, dtype=np.float64); lin_w /= lin_w.sum()
        tree_w = np.asarray(tree_w, dtype=np.float64); tree_w /= tree_w.sum()
        sc = np.zeros(n)
        for fi, (_, va_idx) in enumerate(splits):
            nv = float(len(va_idx))
            bl = sum(w * (rankdata(preds[k][fi]) / nv) for w, k in zip(lin_w, lin_keys))
            bt = sum(w * (rankdata(preds[k][fi]) / nv) for w, k in zip(tree_w, tree_keys))
            b = lin_frac * (rankdata(bl) / nv) + (1.0 - lin_frac) * (rankdata(bt) / nv)
            sc[fi] = concordance_index(t[va_idx], b, e[va_idx])
        print(summarize_scores(lbl, sc, ref))
        return sc

    print("--- STRICT 60/40 BUCKET-NORMALIZED ENSEMBLES ---")
    # V7 ST1 Branch (keeps 100% VS/QS/ECG/windows/prior_rad + v6_pr_extra!)
    st1_s = ens("V7_ST1 (229f, 60L/40T)",
                ["V7_229_LL", "V7_229_LN", "V7_229_ST4", "V7_229_Efron", "V7_229_Rank"],
                [0.28, 0.24, 0.22, 0.12, 0.14],
                ["V7_229_GBLL", "V7_229_GBLN"], [0.55, 0.45], lin_frac=0.60)
    st1_rob = ens("V7_ST1 (+rob, 60L/40T)",
                  ["V7_229_LL", "V7_229_LL_rob", "V7_229_LN", "V7_229_ST4", "V7_229_Efron", "V7_229_Rank"],
                  [0.22, 0.12, 0.22, 0.18, 0.12, 0.14],
                  ["V7_229_GBLL", "V7_229_GBLN"], [0.55, 0.45], lin_frac=0.60)
    # V7 ST2 Branch (GOLD-137f linear AFT + 229f tree AFT!)
    st2_s = ens("V7_ST2 (G137L+229T, 65L/35T)",
                ["G137_LL", "G137_LN", "G137_ST4", "G137_Rank", "G137_Efron", "V7_229_LL"],
                [0.24, 0.24, 0.20, 0.12, 0.08, 0.12],
                ["V7_229_GBLL", "V7_229_GBLN"], [0.55, 0.45], lin_frac=0.65)
    st2_pure = ens("V7_ST2 (G137 pure, 70L/30T)",
                   ["G137_LL", "G137_LN", "G137_ST4", "G137_Rank", "G137_Efron"],
                   [0.28, 0.28, 0.24, 0.12, 0.08],
                   ["V7_229_GBLL", "V7_229_GBLN"], [0.55, 0.45], lin_frac=0.70)
    return st1_s, st1_rob, st2_s, st2_pure


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values.astype(np.float64)
    e = tr["PROGRESS"].values.astype(np.int64)
    v6, v4_ti = build_v6_features(tr, sides)
    gold_cols = pd.read_csv(str(Path(__file__).resolve().parent.parent / "src" / "gold_cols.csv"), header=None)[0].tolist()
    pr_extra = [c for c in v6.columns if c.startswith("pr_") and c not in v4_ti.columns]
    print(f"pr_extra ({len(pr_extra)}f): {pr_extra}")
    eval_block(v6, v4_ti, pr_extra, gold_cols, t, e, seed=42, label="PRIMARY CV")
    eval_block(v6, v4_ti, pr_extra, gold_cols, t, e, seed=2026, label="UNSEEN SEED CV")


if __name__ == "__main__":
    main()
