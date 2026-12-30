<div align="center">

# Novartis — Breast Cancer Progression Prediction

**Leak-free, domain-shift-robust survival-analysis pipeline (Cox PH & custom non-PH AFT) for ranking progression-free survival from Day 0–99 clinical records.**

<p>
  <a href="https://github.com/rishiprannav1/novartis-breast-cancer-progression/actions/workflows/ci.yml"><img src="https://github.com/rishiprannav1/novartis-breast-cancer-progression/actions/workflows/ci.yml/badge.svg" alt="CI Status"/></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python 3.9+"/>
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"/>
  <img src="https://img.shields.io/badge/Validation-100--Fold%20Stratified%20CV-10B981" alt="100-Fold CV"/>
  <img src="https://img.shields.io/badge/Best%20Public%20LB-0.71-0284C7" alt="Best Public LB 0.71"/>
  <img src="https://img.shields.io/badge/Kaggle-Offline%20Rerun%20Safe-6366F1" alt="Offline Safe"/>
</p>

<p>
  <a href="#results-summary">Results</a> •
  <a href="#visual-highlights">Visual Gallery</a> •
  <a href="#pipeline-architecture">Architecture</a> •
  <a href="#engineering-rigor">Engineering Rigor</a> •
  <a href="#key-lessons--negative-results">Lessons Learned</a> •
  <a href="#how-to-reproduce">Reproduce</a>
</p>

</div>

---

## Executive Highlights

| Metric | Result | Context |
|---|---|---|
| **CV Gain Over Clinical Baseline** | **`+0.03037` C-index** | `0.62067` → **`0.65104`** (100-fold mean, `V7 ST2` branch; `p < 1e-5`) |
| **Best Public Leaderboard** | **`0.71`** | `V5 Non-PH LogLog + LogNorm AFT` *(offline rerun on hidden ~920-patient mix)* |
| **ECG Physics Data Recovery** | **`77%` recovered (`494/644`)** | Exact Fridericia `QTcF` reconstructed without `QRSINTERV`/`PRINTERV` (max err `0.05`) |
| **Domain-Shift Immunity** | **`Δ = 0.0000` / `+0.0009`** | Unchanged under masked `QRS/PR` (`S1`) and 50% thinned visits (`S2`) |
| **Automated Verification** | **CI + Unit Tests + Hygiene Gate** | Synthetic survival recovery, edge-case torture tests, zero-data/zero-output checks |

---

## The Problem & Evaluation Metric

- **Task:** Rank patients by risk of earlier breast cancer progression (`higher prediction = higher risk`) using only baseline and longitudinal clinical records up to **Day 99**. All patients satisfy `PROGRESSDAY > 99`.
- **Targets:** `PROGRESS` (`1` = progressed, `0` = censored) and `PROGRESSDAY` (days).
- **Metric:** Equally weighted mean of **Harrell's C-index** computed separately within each study cohort:

$$\text{Score} = \frac{1}{2}\,C(\text{STUDYTYPE} = 1) + \frac{1}{2}\,C(\text{STUDYTYPE} = 2)$$

where `C = lifelines.utils.concordance_index(PROGRESSDAY, -pred, PROGRESS)`.

- **The Core Challenge (Domain Shift):** The **entire training set (`1,146` patients, `606` events = `52.88%`)** comes from an observational registry (`STUDYTYPE = 2`), while the hidden rerun test set (~`920` patients; `35%` Public LB / `65%` Private LB) mixes **`~574` registry (`STUDYTYPE = 2`)** and **`~346` interventional clinical-trial (`STUDYTYPE = 1`)** patients — with `60` trial-only active columns (`THERAPY5`, `SAEHLG_{10,29,37}`, `56` `CMATC_*`) and missing `QRSINTERV`/`PRINTERV` in `STUDYTYPE = 1`.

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

## Results Summary

All local CV results use **10×5 Repeated Stratified CV (`50` folds, `seed = 42`)** on `STUDYTYPE = 2` training data only; `V6` and `V7` were additionally validated on an **independent unseen seed (`seed = 2026`, `100` total folds)**.

| Version | Notebook | Key Architectural Change | Primary 50f CV | Unseen 50f CV | Public LB |
|---|---|---|---:|---:|---:|
| Baseline | *(script)* | `28f` clinical Ridge Cox (`l2 = 0.05`) | `0.62067 ± 0.02186` | — | — |
| **V1** | `v1_baseline_ensemble.ipynb` | 6-model Cox/AFT rank-avg (`123f`) | `0.64182 ± 0.02157` | — | `0.70` *(Rank 2589)* |
| **V3** | `v3_rank_cox_ensemble.ipynb` | `209f` (`PTMEDSTARTDAY`, `RADIOSTARTDAY`) + `SmoothRankCox` | `0.64315 ± 0.02122` | — | `0.70` *(Rank 2433)* |
| **V4** | `v4_per_study_routed_trial_invariant.ipynb` | Per-study routed `223f` Trial-Invariant (`ST1`) + `65/35` (`ST2`) | `0.64392 ± 0.02112` | — | `0.70` |
| **V5** | `v5_non_ph_aft_ensemble.ipynb` | **Non-PH `LogLog` + `LogNorm` AFT + GBDT AFT + XGB/CB (`TI-223f`)** | `0.64634 ± 0.02095` | `0.64591`* | **`0.71` (Best LB)** |
| **V6** | `v6_dual_view_gold_aft.ipynb` | Dual-View `GOLD-137f` (pruned `VS/QS/windows`) + `TI-223f` hedge | `0.64986 ± 0.02275`† | `0.65019`† | `0.70` |
| **V7** | `v7_routed_st1_229f_st2_g137.ipynb` | Routed `ST1: TI-229f (60L/40T)` + `ST2: G137L/229T (70L/30T)` | `0.64662` / `0.65086`‡ | `0.64763` / `0.65122`‡ | `0.70` |

*\*`0.64591` is single `V5 EN-LogLogAFT (223f)` on unseen `seed = 2026`. †`V6` recorded CV included `DeepAFT` (`0.6145`), removed from the shipped notebook. ‡`V7` reports separate branch CVs (`ST1` / `ST2`).*

---

## Visual Gallery

### 1. Why Non-PH AFT Beat Cox PH — Event Fraction & Censoring Dynamics
Events dominate Days `100–1300` (`66–74%` per bin), then drop sharply after a Day `1300` administrative censoring wave (`0–25%`), motivating heavy-tailed **Log-Logistic / Log-Normal / Student-t AFT** models over proportional-hazards assumptions.

![Event Fraction and Censoring Distribution by Follow-Up Time](assets/event_fraction_by_time.png)

### 2. Cross-Validation Progression Across 50–100 Folds
Every architectural iteration improved `STUDYTYPE = 2` CV monotonically, verified on an independent unseen CV seed (`seed = 2026`, gold diamonds).

![CV Score Progression by Version](assets/cv_by_version.png)

### 3. Local CV vs. Public Leaderboard (2-Decimal Rounding)
Visualizing the exact rounding bands (`[0.695, 0.705)` vs. `[0.705, 0.715)`) illustrates why small `STUDYTYPE = 1` shifts can move displayed LB scores independently of `STUDYTYPE = 2` CV.

![Local CV vs Public Leaderboard](assets/cv_vs_public_lb.png)

### 4. Most Stable Predictors Across 50 CV Folds
Standardized `ElasticNetCox` coefficients and selection frequencies (`|coef| > 0.02`) across 50 folds highlight clinically coherent breast-cancer risk factors (**association, not causation**).

![Top 16 Stable Predictors Forest Plot](assets/top_predictors_forest.png)

### 5. Domain-Shift Robustness & Cross-Arm Treatment Transfer
Perturbation stress tests simulate exact `STUDYTYPE = 1` failure modes (`QRS/PR` masking, `50%` visit thinning, `40%` missing prior history) alongside cross-arm `THERAPY1 ↔ THERAPY2` transfer.

![Domain-Shift Stress Tests](assets/domain_shift_stress_tests.png)

---

## Engineering Rigor

- **Custom From-Scratch Exact Survival Solvers:** Analytical gradients verified and implemented in NumPy/SciPy for **Breslow Cox**, **Efron Cox**, **Elastic-Net Log-Logistic AFT**, **Elastic-Net Log-Normal AFT** (inverse Mills ratio), **Heavy-Tailed Student-t AFT (`df = 4, 2.5`)**, **Weibull AFT**, **Smooth Pairwise C-index RankCox**, and custom **Gradient-Boosted Log-Logistic & Log-Normal AFT trees**.
- **Strict Zero-Leakage Discipline:** Every imputer, scaler, feature filter, and rare-category threshold is fitted strictly inside the training fold. No target encoding across folds; zero records after Day `99`.
- **Production-Grade Defensive Inference:** Every Kaggle submission notebook runs **100% offline** (zero internet), discovers `/kaggle/input` dynamically, handles empty side tables, unseen categories, string `STUDYTYPE`, all-NaN columns, and falls back gracefully to `RidgeCox` with strict finiteness assertions.
- **Automated CI & Unit Testing:** GitHub Actions runs synthetic right-censored recovery tests, exact Harrell's C-index checks, Fridericia `QTcF` recovery tests, AST syntax checks on all `.py` and `.ipynb` files, notebook-output cleanliness checks, and broken-link checks on every push.

---

## Key Lessons & Negative Results

<details>
<summary><b>Click to expand: What worked, what failed, and why CV ≠ Public LB</b></summary>

### What Worked
1. **Prior therapy timing dominates:** `PriorMED.PTMEDSTARTDAY` max (`C = 0.6127`) and `PriorRAD.RADIOENDDAY` max (`C = 0.5894`) were the strongest single predictors alongside `METALOC4` (`C = 0.5666`), `HISTGRAD`, `AGEGROUP`, receptor status, and early `ECOG` deterioration.
2. **Physics-based ECG recovery:** Verified exact Fridericia formula (`QTCFTIME = QTINTERV / (RRINTERV/1000)^(1/3)`, max abs error `0.04999`) to recover **494/644 (77%)** missing `QTCFTIME` rows cleanly without `QRSINTERV`/`PRINTERV`.
3. **Non-PH AFT breakthrough:** Moving from Cox PH to heavy-tailed `Log-Logistic`, `Log-Normal`, and `Student-t` AFT (linear + boosted trees) delivered the largest joint jump (`0.64392 → 0.64634` CV; `0.70 → 0.71` Public LB).
4. **Trial-invariant feature design:** Dropping registry-specific quirks (`SAE*`, `CTC*`, `MH*`, `CM*`, `AEACNRIB`, `THERAPY*`, `RECSTATUS_isna`, `ETHNIC`, `STAGEBSL`, `QRS/PR`, visit counts) improved stress-test robustness **and** local CV.

### What Failed (Kept Out of Final Ensembles)
- **Raw high-dimensional tables in dense Ridge Cox:** `vs_longitudinal` (`-0.0061`), `ecg_safe` (`-0.0080`), `safety_soc` (`-0.0080`), `safety_hlg` (`-0.0094`), `schedule_counts` (`-0.0044`), `ecg_qrs_pr` (`-0.0036`).
- **Alternative surrogates & deep nets:** `PyTorch DeepLogLogAFT` (`0.6145`), `MLP Martingale` (`0.6054`), `RBF Kernel Martingale` (`0.6279`), `HistGBDT Martingale` (`0.6262`), `MultiHorizon IPCW` (`0.6285–0.6297`), `GBDT Pairwise-C` (`0.6322`), `Martingale ExtraTrees` (`0.6279`), `RobustScaler` (`-0.013` vs `StandardScaler`).
- **Blind feature expansion (`223f → 303f`):** Hurt linear AFT (`0.6441 → 0.6423`, `p = 0.0019`).
- **Landmark time offsets (`t - 50 / t - 80 / t - 99`):** Flat-to-slightly worse inside `LogLogAFT`.

### Why Higher Local CV Did Not Guarantee a Higher Public LB
- **Unseen `STUDYTYPE = 1` half:** Pruning `VS`, `QS`, and Day ≥ 45 vs ≤ 7 windows (`GOLD-137f`) boosted `STUDYTYPE = 2` CV by `+0.0043` (`p = 0.00014`), yet `V6` dropped from `0.71 → 0.70` — indicating those protocol-mandated assessments carry cleaner signal in clinical trials.
- **2-decimal rounding on a small split:** Public LB evaluates ~`35%` of test (`~120` `ST1` + `~200` `ST2`) rounded to `0.01`.
- **Effective linear vs. tree share:** In `V5`, auto-enabled `XGBoost` + `CatBoost` elevated the native-NaN nonlinear tree share above `50%`, slightly outperforming `V7`'s stricter `60–70%` linear weighting on the Public LB.

</details>

---

## Repository Structure

```text
novartis-breast-cancer-progression/
├── .github/workflows/ci.yml        # Automated unit tests, syntax, leakage & link checks
├── README.md                       # Portfolio overview & results showcase
├── LICENSE                         # MIT License (code only; no competition data)
├── pyproject.toml                  # Package metadata & pytest configuration
├── requirements.txt                # Reproducible Python dependencies
├── CONTRIBUTING.md                 # Data-hygiene & CV reporting standards
├── SECURITY.md                     # Privacy, zero-PII & secret-handling policy
├── .gitignore                      # Blocks datasets, submissions, models & secrets
├── notebooks/                      # Self-contained offline Kaggle notebooks (outputs cleared)
│   ├── v1_baseline_ensemble.ipynb
│   ├── v3_rank_cox_ensemble.ipynb
│   ├── v4_per_study_routed_trial_invariant.ipynb
│   ├── v5_non_ph_aft_ensemble.ipynb             # Best Public LB: 0.71
│   ├── v6_dual_view_gold_aft.ipynb
│   └── v7_routed_st1_229f_st2_g137.ipynb        # Best 100-fold CV: 0.65104 (ST2 branch)
├── src/                            # Reusable survival-modeling & feature modules
│   ├── __init__.py
│   ├── pipeline_core.py            # Exact Harrell C-index, Breslow Cox, CV & stress tests
│   ├── features.py                 # Modular aggregators + Fridericia QTcF recovery
│   ├── surgical_features.py        # Shift-safe curated clinical feature builder
│   ├── gold_cols.csv               # Verified 137-feature GOLD-137f list
│   └── generate_submission.py      # Local submission verification script
├── experiments/                    # Reproducible research, ablation & plotting scripts
│   ├── run_ablation.py ... lab_v7_verify.py
│   └── make_plots.py               # Generates all 5 figures in assets/ from real numbers
├── tests/
│   └── test_pipeline.py            # Synthetic unit tests (C-index, Cox, QTcF, empty tables)
├── docs/
│   └── methodology_and_experiment_log.md
└── assets/                         # Publication-grade README visualizations (PNG)
    ├── cv_by_version.png
    ├── cv_vs_public_lb.png
    ├── event_fraction_by_time.png
    ├── top_predictors_forest.png
    └── domain_shift_stress_tests.png
```

---

## How to Reproduce

### Kaggle Rerun (Offline)
1. Import any notebook from `notebooks/` (recommended: `v5_non_ph_aft_ensemble.ipynb` for best Public LB `0.71`, or `v7_routed_st1_229f_st2_g137.ipynb` for highest 100-fold CV).
2. Attach the competition dataset, keep **Internet OFF**, **Accelerator = None (CPU)**.
3. Click **Save & Run All (Commit)** and submit `submission.csv`.

### Local Tests & Experiments
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests (zero competition data needed)
python -m unittest discover -s tests -v

# Regenerate all 5 README figures from logged numbers
python experiments/make_plots.py

# Run full experiments (requires your own gitignored copy of competition data)
export NOVARTIS_DATA_DIR=/path/to/competition_data
python experiments/run_ablation.py
python experiments/lab_v7_verify.py
```

---

## Limitations & Responsible Use

- **Zero `STUDYTYPE = 1` training data:** Local CV reflects observational registry (`STUDYTYPE = 2`) data only; trial generalization is assessed via domain-shift stress tests and Public LB feedback.
- **No external weights:** Models requiring downloaded pretrained weights were excluded to honor Kaggle's offline rerun and sponsor-licensing rules.
- **Association ≠ causation:** Standardized feature weights quantify predictive associations within Day `0–99` records, not causal clinical effects.
- **Data excluded:** No Novartis/Kaggle competition data, patient IDs, or submission files are included.

---

## License

Code, notebooks, documentation, and visualizations are released under the [MIT License](LICENSE). Competition data remains subject to Novartis / Kaggle terms and is not distributed in this repository.
