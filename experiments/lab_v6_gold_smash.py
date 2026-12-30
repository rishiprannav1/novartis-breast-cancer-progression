from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline_core import load_raw_data, concordance_index, make_cv_splits, summarize_scores
from lab_v5 import EfronElasticNetCox
from lab_v5_aft_breakthrough import ElasticNetLogLogisticAFT, ElasticNetLogNormalAFT, GradientBoostedLogLogisticAFT
from lab_v5_push_065 import GradientBoostedLogNormalAFT
from lab_v6_breakthrough import build_v6_features, ElasticNetStudentTAFT
from tune_v3 import SmoothRankCox


class _WideDeepAFTNet(nn.Module):
    def __init__(self, in_dim, hidden=48, dropout=0.45):
        super().__init__()
        self.wide = nn.Linear(in_dim, 1, bias=False)
        self.deep = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1, bias=False),
        )
        self.b0 = nn.Parameter(torch.zeros(1))
        self.log_s = nn.Parameter(torch.tensor(-0.15))

    def forward(self, x):
        return self.b0 + self.wide(x).squeeze(-1) + 0.35 * self.deep(x).squeeze(-1), torch.clamp(self.log_s, -1.5, 1.5)


class PyTorchDeepLogLogAFT:
    """Wide-and-Deep Residual PyTorch Log-Logistic AFT with exact right-censored MLE loss."""
    def __init__(self, hidden=48, dropout=0.45, lr=8e-3, epochs=120, wd=1e-2, l1_wide=0.04, seed=42):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.wd = wd
        self.l1_wide = l1_wide
        self.seed = seed

    def fit(self, X, times, events):
        torch.manual_seed(self.seed)
        X = np.asarray(X, dtype=np.float64)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.imp_ = SimpleImputer(strategy="median")
        Xi = self.imp_.fit_transform(X[:, self.keep_])
        self.sc_ = StandardScaler()
        Xs = self.sc_.fit_transform(Xi)
        self.nz_ = self.sc_.scale_ > 1e-8
        Xs = np.clip(Xs[:, self.nz_], -5.0, 5.0).astype(np.float32)

        log_t = np.log(np.maximum(np.asarray(times, dtype=np.float64), 1.0)).astype(np.float32)
        e = np.asarray(events, dtype=np.float32)
        n_ev = max(float(e.sum()), 1.0)

        xt = torch.from_numpy(Xs)
        yt = torch.from_numpy(log_t)
        et = torch.from_numpy(e)

        net = _WideDeepAFTNet(Xs.shape[1], hidden=self.hidden, dropout=self.dropout)
        with torch.no_grad():
            net.b0.fill_(float(np.median(log_t)))
        opt = torch.optim.AdamW([
            {"params": net.wide.parameters(), "weight_decay": 0.15},
            {"params": net.deep.parameters(), "weight_decay": 0.10},
            {"params": [net.b0, net.log_s], "weight_decay": 0.0},
        ], lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            mu, log_s = net(xt)
            s = torch.exp(log_s)
            z = torch.clamp((yt - mu) / s, -15.0, 15.0)
            lsp = torch.nn.functional.softplus(z)
            nll = -torch.sum(et * (z - log_s) - (1.0 + et) * lsp) / n_ev
            loss = nll + self.l1_wide * torch.sum(torch.sqrt(net.wide.weight ** 2 + 1e-4))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
        net.eval()
        self.net_ = net
        return self

    def predict_risk(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep_]
        Xs = np.clip(self.sc_.transform(self.imp_.transform(X))[:, self.nz_], -5.0, 5.0).astype(np.float32)
        with torch.no_grad():
            mu, _ = self.net_(torch.from_numpy(Xs))
        return -mu.numpy().astype(np.float64)


def run_suite(v6, v4_ti, gold_cols, t, e, seed, label):
    splits = make_cv_splits(e, n_splits=5, n_repeats=10, seed=seed)
    n = len(splits)
    Xg = v6[gold_cols].values.astype(np.float64)
    gold_no_ecg = [c for c in gold_cols if not c.startswith("ecg_")]
    Xg_ne = v6[gold_no_ecg].values.astype(np.float64)
    Xti = v4_ti.values.astype(np.float64)

    names = ["V5_LL_223", "GOLD_LL", "GOLD_LN", "GOLD_ST4", "GOLD_NOECG_LL",
             "GOLD_Efron", "GOLD_Rank", "GOLD_GBLL", "GOLD_GBLN", "GOLD_DeepAFT", "TI_LL_223"]
    preds = {k: [] for k in names}
    scs = {k: np.zeros(n) for k in names}

    for fi, (tr_idx, va_idx) in enumerate(splits):
        ttr, etr, tva, eva = t[tr_idx], e[tr_idx], t[va_idx], e[va_idx]
        def add(k, p):
            p = np.nan_to_num(p, nan=0.0)
            preds[k].append(p)
            scs[k][fi] = concordance_index(tva, p, eva)

        add("V5_LL_223", ElasticNetLogLogisticAFT(l1=0.05, l2=1.0).fit(Xti[tr_idx], ttr, etr).predict_risk(Xti[va_idx]))
        add("TI_LL_223", preds["V5_LL_223"][-1])
        add("GOLD_LL", ElasticNetLogLogisticAFT(l1=0.04, l2=1.0).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))
        add("GOLD_LN", ElasticNetLogNormalAFT(l1=0.04, l2=1.0).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))
        add("GOLD_ST4", ElasticNetStudentTAFT(nu=4.0, l1=0.04, l2=1.0).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))
        add("GOLD_NOECG_LL", ElasticNetLogLogisticAFT(l1=0.04, l2=1.0).fit(Xg_ne[tr_idx], ttr, etr).predict_risk(Xg_ne[va_idx]))
        add("GOLD_Efron", EfronElasticNetCox(l1=0.06, l2=0.5).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))
        add("GOLD_Rank", SmoothRankCox(l1=0.05, l2=0.5, temp=0.5, max_pairs=7500, seed=seed + fi).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]))
        add("GOLD_GBLL", np.mean([GradientBoostedLogLogisticAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=28, subsample=0.75, colsample=0.38, scale=0.85, seed=seed + fi + 1000 * s).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]) for s in range(3)], axis=0))
        add("GOLD_GBLN", np.mean([GradientBoostedLogNormalAFT(n_estimators=220, learning_rate=0.025, max_depth=3, min_samples_leaf=28, subsample=0.75, colsample=0.38, scale=0.95, seed=seed + 500 + fi + 1000 * s).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]) for s in range(3)], axis=0))
        add("GOLD_DeepAFT", np.mean([PyTorchDeepLogLogAFT(hidden=48, dropout=0.45, lr=8e-3, epochs=110, l1_wide=0.04, seed=seed + fi + 100 * s).fit(Xg[tr_idx], ttr, etr).predict_risk(Xg[va_idx]) for s in range(2)], axis=0))

    ref = scs["V5_LL_223"]
    print(f"\n================ {label} (seed={seed}, 50 folds) ================")
    for k in ["V5_LL_223", "GOLD_LL", "GOLD_LN", "GOLD_ST4", "GOLD_NOECG_LL", "GOLD_Efron", "GOLD_Rank", "GOLD_GBLL", "GOLD_GBLN", "GOLD_DeepAFT"]:
        print(summarize_scores(k, scs[k], None if k == "V5_LL_223" else ref))

    def ens(lbl, keys, w):
        w = np.asarray(w, dtype=np.float64) / np.sum(w)
        sc = np.zeros(n)
        for fi, (_, va_idx) in enumerate(splits):
            b = sum(wi * (rankdata(preds[k][fi]) / len(va_idx)) for wi, k in zip(w, keys))
            sc[fi] = concordance_index(t[va_idx], b, e[va_idx])
        print(summarize_scores(lbl, sc, ref))
        return sc

    print("--- ENSEMBLES ---")
    e1 = ens("V6_GOLD_PURE_AFT", ["GOLD_LL", "GOLD_LN", "GOLD_ST4", "GOLD_GBLL", "GOLD_GBLN"], [0.22, 0.18, 0.20, 0.22, 0.18])
    e2 = ens("V6_GOLD_ALL_FAM", ["GOLD_LL", "GOLD_LN", "GOLD_ST4", "GOLD_Efron", "GOLD_Rank", "GOLD_GBLL", "GOLD_GBLN", "GOLD_DeepAFT"], [0.16, 0.12, 0.14, 0.08, 0.08, 0.18, 0.14, 0.10])
    e3 = ens("V6_GOLD_80_TI20", ["GOLD_LL", "GOLD_LN", "GOLD_ST4", "GOLD_GBLL", "GOLD_GBLN", "GOLD_DeepAFT", "TI_LL_223"], [0.18, 0.12, 0.14, 0.18, 0.12, 0.08, 0.18])
    e4 = ens("V6_NOECG_AFT", ["GOLD_NOECG_LL", "GOLD_LN", "GOLD_ST4", "GOLD_GBLL", "GOLD_GBLN", "GOLD_DeepAFT"], [0.20, 0.14, 0.16, 0.20, 0.16, 0.14])
    return e1, e2, e3, e4


def main():
    tr, sides = load_raw_data(split="train")
    t = tr["PROGRESSDAY"].values.astype(np.float64)
    e = tr["PROGRESS"].values.astype(np.int64)
    v6, v4_ti = build_v6_features(tr, sides)
    gold_cols = pd.read_csv(str(Path(__file__).resolve().parent.parent / "src" / "gold_cols.csv"), header=None)[0].tolist()
    print(f"Loaded GOLD={len(gold_cols)}f, GOLD_NO_ECG={sum(not c.startswith('ecg_') for c in gold_cols)}f, TI={v4_ti.shape[1]}f")

    # CRITICAL: Check on BOTH original seed=42 AND completely UNSEEN seed=2026 (= 100 folds total!)
    run_suite(v6, v4_ti, gold_cols, t, e, seed=42, label="PRIMARY CV")
    run_suite(v6, v4_ti, gold_cols, t, e, seed=2026, label="UNSEEN-SEED GENERALIZATION CV")


if __name__ == "__main__":
    main()
