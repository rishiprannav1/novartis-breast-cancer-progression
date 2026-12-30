# Novartis — Breast Cancer Progression Prediction

End-to-end, leak-free survival-analysis pipeline for ranking relative risk of earlier breast cancer progression using early clinical records (up to Day 99) across observational registry and interventional clinical-trial cohorts.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Task](https://img.shields.io/badge/Task-Survival%20Analysis-0EA5E9)
![Validation](https://img.shields.io/badge/CV-10x5%20Stratified%20%2850--100%20folds%29-10B981)
![Best%20LB](https://img.shields.io/badge/Best%20Public%20LB-0.71-0284C7)
![Offline](https://img.shields.io/badge/Kaggle-Offline%20Safe-6366F1)

---

## Problem & Evaluation Metric

- **Objective:** Rank patients by risk of earlier disease progression (higher prediction = higher risk) using only baseline and longitudinal records collected up to **Day 99**. All patients satisfy `PROGRESSDAY > 99`.
- **Targets:** `PROGRESS` (`1` = progressed, `0` = censored) and `PROGRESSDAY` (days).
- **Metric:** Equally weighted mean of **Harrell's C-index** computed separately within each study type:

$$\text{Score} = \frac{1}{2}\,C(\text{STUDYTYPE} = 1) + \frac{1}{2}\,C(\text{STUDYTYPE} = 2)$$

where `C = lifelines.utils.concordance_index(PROGRESSDAY, -pred, PROGRESS)`.

---

## Data Summary (Aggregate Only)

No competition data, patient rows, or patient IDs are stored in this repository.

- **Training set (`STUDYTYPE = 2`, observational registry only):** `1,146` patients (`295` columns), **`606` progressed (`52.88%`)**, `540` censored (`47.12%`).
- **Follow-up range:** `PROGRESSDAY` spans `100–2515` days (event median: `556` days, IQR `293–917`; censored median: `1425` days, IQR `577–1782`).
- **Test set (hidden rerun):** ~`920` patients (`~574` `STUDYTYPE = 2` registry + `~346` `STUDYTYPE = 1` clinical trial). Public LB = `35%`, Private LB = `65%`. The visible `test.csv` contains 6 synthetic rows.
- **Side tables (0..n rows per patient):** `VS`, `ECOG`, `ECG`, `QS1`, `QS2`, `PriorMED`, `PriorRAD`, `PriorSUR` — **0 records after Day 99**.
- **Known cross-study differences:** `60` columns (including `THERAPY5`, `SAEHLG_{10,29,37}`, and `56` `CMATC_*`) are all-zero in train but active in `STUDYTYPE = 1`; `QRSINTERV` and `PRINTERV` are missing in `STUDYTYPE = 1`.

![Event Fraction and Censoring Distribution by Follow-Up Time](assets/event_fraction_by_time.png)

*Events dominate Days `100–1300` (`66–74%` per bin), followed by a sharp administrative censoring wave after Day `1300` — motivating non-proportional-hazards AFT modeling over pure Cox PH.*

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Tables (Day <= 99)<br/>train/test + 8 side tables"] --> B["Domain Feature Engineering<br/>Fridericia QTcF recovery,<br/>PriorTx & TFI, QoL polarity,<br/>ECOG & VS/ECG windows"]
    B --> C["Trial-Invariant Filter<br/>Drop QRS/PR, visit counts,<br/>AE/CM/MH/SOC/THERAPY quirks"]
    C --> D1["View 1: TI-223f / TI-229f<br/>(Keeps VS, QS, ECG, windows)"]
    C --> D2["View 2: GOLD-137f<br/>(Registry-pruned + v6_pr_extra)"]
    D1 --> E1["Non-PH AFT Models<br/>EN-LogLog / EN-LogNorm / Student-t<br/>GBDT LogLog & LogNorm AFT<br/>Optional XGB AFT & CatBoost Cox"]
    D2 --> E2["GOLD Linear AFT & Rankers<br/>EN-LogLog / EN-LogNorm / Student-t<br/>SmoothRankCox / Efron Cox"]
    E1 --> F["Within-STUDYTYPE<br/>Rank Averaging"]
    E2 --> F
    F --> G["submission.csv<br/>(USUBJID, prediction)"]
```

---

## Results Summary (CV vs. Public Leaderboard)

All local CV figures use **10×5 Repeated Stratified CV (`50` folds, `seed = 42`)** on `STUDYTYPE = 2` training data only; `V6` and `V7` were additionally validated on an **independent unseen seed (`seed = 2026`, `100` total folds)**.

| Version | Notebook | Description | Primary 50f CV | Unseen 50f CV | Public LB |
|---|---|---|---:|---:|---:|
| Baseline | *(script)* | `28f` clinical Ridge Cox (`l2 = 0.05`) | `0.62067 ± 0.02186` | — | — |
| **V1** | `v1_baseline_ensemble.ipynb` | 6-model Cox/AFT rank-avg (`123f`) | `0.64182 ± 0.02157` | — | `0.70` *(Rank 2589)* |
| **V3** | `v3_rank_cox_ensemble.ipynb` | `209f` (`PTMEDSTARTDAY`, `RADIOSTARTDAY`) + `SmoothRankCox` | `0.64315 ± 0.02122` | — | `0.70` *(Rank 2433)* |
| **V4** | `v4_per_study_routed_trial_invariant.ipynb` | Per-study routed `223f` Trial-Invariant (`ST1`) + `65/35` (`ST2`) | `0.64392 ± 0.02112` | — | `0.70` |
| **V5** | `v5_non_ph_aft_ensemble.ipynb` | **Non-PH `LogLog` + `LogNorm` AFT + GBDT AFT + XGB/CB (`TI-223f`)** | `0.64634 ± 0.02095` | `0.64591`* | **`0.71` (Best LB)** |
| **V6** | `v6_dual_view_gold_aft.ipynb` | Dual-View `GOLD-137f` (pruned `VS/QS/windows`) + `TI-223f` hedge | `0.64986 ± 0.02275`† | `0.65019`† | `0.70` |
| **V7** | `v7_routed_st1_229f_st2_g137.ipynb` | Routed `ST1: TI-229f (60L/40T)` + `ST2: G137L/229T (70L/30T)` | `0.64662` / `0.65086`‡ | `0.64763` / `0.65122`‡ | `0.70` |

*\*`0.64591` is single `V5 EN-LogLogAFT (223f)` on unseen `seed = 2026`. †`V6` CV included `DeepAFT` (`0.6145`), which was removed from the shipped notebook. ‡`V7` reports separate branch CVs (`ST1` / `ST2`).*

![CV Score Progression by Version](assets/cv_by_version.png)

![Local CV vs Public Leaderboard](assets/cv_vs_public_lb.png)

---

## Key Lessons & What Failed

### What Worked
1. **Prior therapy timing dominates:** `PriorMED.PTMEDSTARTDAY` max (`C = 0.6127`) and `PriorRAD.RADIOENDDAY` max (`C = 0.5894`) were the strongest individual predictors alongside `METALOC4` (`C = 0.5666`), histological grade, age group, receptor status, and early `ECOG` deterioration.
2. **Physics-based ECG recovery:** Verified exact Fridericia formula (`QTCFTIME = QTINTERV / (RRINTERV/1000)^(1/3)`, max error `0.04999`) and recovered **494/644 (77%)** missing `QTCFTIME` rows using `QTINTERV` and `EGHEARTRAT` without touching `QRSINTERV`/`PRINTERV`.
3. **Non-proportional-hazards AFT breakthrough:** Switching from Cox PH to **Elastic-Net Log-Logistic, Log-Normal, and Student-t (`df = 4`) AFT** plus custom exact non-PH **Gradient-Boosted Log-Logistic & Log-Normal AFT trees** drove our largest architectural jump on both CV (`0.64392 → 0.64634`) and Public LB (`0.70 → 0.71`).
4. **Trial-invariant feature design:** Dropping registry-specific quirks (`SAE*`, `CTC*`, `MH*`, `CM*`, `AEACNRIB`, `THERAPY*`, `RECSTATUS_isna`, `ETHNIC`, `STAGEBSL`, `QRS/PR`, visit counts) improved generalization under domain-shift stress tests **and** improved `STUDYTYPE = 2` CV.

### What Failed (Verified on 50–100 Folds)
- **Raw high-dimensional tables in dense Ridge Cox:** `vs_longitudinal` (`-0.0061`), `ecg_safe` (`-0.0080`), `safety_soc` (`-0.0080`), `safety_hlg` (`-0.0094`), `schedule_counts` (`-0.0044`), `ecg_qrs_pr` (`-0.0036`).
- **Alternative surrogates & deep models:** `PyTorch DeepLogLogAFT` (`0.6145`), `MLP Martingale` (`0.6054`), `RBF Kernel Martingale` (`0.6279`), `HistGBDT Martingale` (`0.6262`), `MultiHorizon IPCW` (`0.6285–0.6297`), `GBDT Pairwise-C` (`0.6322`), `Martingale ExtraTrees` (`0.6279`), `RobustScaler` (`-0.013` vs `StandardScaler`).
- **Naive feature expansion (`223f → 303f`):** Hurt linear AFT (`0.6441 → 0.6423`, `p = 0.0019`).
- **Landmark time offsets (`t - 50 / t - 80 / t - 99`):** Flat-to-slightly worse inside `LogLogAFT`.

### Why Higher Local CV Did Not Guarantee a Higher Public LB
- **Half the metric is unseen (`STUDYTYPE = 1`):** Local CV evaluates `STUDYTYPE = 2` only. Pruning `VS`, `QS`, and Day ≥ 45 vs ≤ 7 windows (`GOLD-137f`) boosted `STUDYTYPE = 2` CV by `+0.0043` (`p = 0.00014`), yet `V6` dropped from `0.71 → 0.70` — suggesting those protocol-mandated measurements carry cleaner signal in clinical trials.
- **2-decimal rounding & small public split:** Public LB covers ~`35%` of test (`~120` `ST1` + `~200` `ST2`) rounded to `0.01`, so `0.70` spans `[0.695, 0.705)` and `0.71` spans `[0.705, 0.715)`.
- **Effective linear vs. tree weighting:** In `V5`, auto-enabled `XGBoost` + `CatBoost` increased the effective tree share above `50%` (native NaN handling + nonlinear interactions), which slightly outperformed `V7`'s stricter `60–70%` linear weighting on the Public LB.

---

## Repository Structure

```text
novartis-breast-cancer-progression/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── v1_baseline_ensemble.ipynb               # V1 (CV 0.64182, LB 0.70)
│   ├── v3_rank_cox_ensemble.ipynb               # V3 (CV 0.64315, LB 0.70)
│   ├── v4_per_study_routed_trial_invariant.ipynb# V4 (CV 0.64392, LB 0.70)
│   ├── v5_non_ph_aft_ensemble.ipynb             # V5 (CV 0.64634, LB 0.71 — Best LB)
│   ├── v6_dual_view_gold_aft.ipynb              # V6 (CV 0.64986*, LB 0.70)
│   └── v7_routed_st1_229f_st2_g137.ipynb        # V7 (CV 0.64662 / 0.65086, LB 0.70)
├── src/
│   ├── __init__.py
│   ├── pipeline_core.py                         # Exact Harrell C-index, Breslow Cox, CV & stress tests
│   ├── features.py                              # Modular patient-level feature groups + QTcF recovery
│   ├── surgical_features.py                     # Curated shift-safe clinical feature builder
│   ├── gold_cols.csv                            # Verified 137-feature GOLD-137f list
│   └── generate_submission.py                   # Local V1 submission verification script
├── experiments/                                 # Reproducible ablation & validation scripts
│   ├── run_ablation.py
│   ├── run_models_and_ensemble.py
│   ├── run_final_validation.py
│   ├── hunt_v2_features.py
│   ├── tune_v3.py
│   ├── hunt_v4.py
│   ├── validate_v4_final.py
│   ├── lab_v5.py
│   ├── lab_v5_aft_breakthrough.py
│   ├── lab_v5_push_065.py
│   ├── lab_v6_breakthrough.py
│   ├── prune_gold_aft.py
│   ├── lab_v6_gold_smash.py
│   ├── lab_v7_verify.py
│   └── make_plots.py                            # Generates all figures in assets/ from real numbers
├── docs/
│   └── methodology_and_experiment_log.md        # Full phase-by-phase log & top predictors
└── assets/
    ├── cv_by_version.png
    ├── cv_vs_public_lb.png
    └── event_fraction_by_time.png
```

---

## How to Reproduce

### On Kaggle (Code Competition Rerun)
1. Import any notebook from `notebooks/` (recommended: `v5_non_ph_aft_ensemble.ipynb` for best Public LB or `v7_routed_st1_229f_st2_g137.ipynb` for highest 100-fold CV).
2. Attach the competition dataset and keep **Internet OFF**, **Accelerator = None (CPU)**.
3. Click **Save & Run All (Commit)** and submit `submission.csv`.

### Locally
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export NOVARTIS_DATA_DIR=/path/to/competition_data   # gitignored; never commit
python experiments/run_ablation.py
python experiments/lab_v7_verify.py
python experiments/make_plots.py                     # regenerates assets/*.png
```

---

## Limitations

- **Zero `STUDYTYPE = 1` training data:** All local cross-validation scores measure observational registry (`STUDYTYPE = 2`) performance only; trial generalization is tested indirectly via domain-shift stress tests and Public LB feedback.
- **No external weights / TabPFN:** Because Kaggle reruns require Internet OFF and commercial-safe licensing, tabular foundation models requiring downloaded weights were excluded.
- **No private LB yet:** Final Private LB (`65%` of test) determines standing after competition close; `V5` (`0.71` Public LB) and `V7` (`0.65104` 100-fold CV) represent complementary selections.
- **Association, not causation:** Model feature importances reflect predictive associations within Day `0–99` records, not causal treatment effects.
