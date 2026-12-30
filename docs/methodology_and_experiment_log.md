# Novartis — Breast Cancer Progression Prediction: Methodology & Experiment Log

## Executive Summary

We executed an end-to-end, leak-free survival-analysis workflow on the **Novartis - Breast Cancer Progression Prediction** dataset (`1,146` training patients, `606` events = `52.88%`, all `STUDYTYPE = 2`) using **10×5 Repeated Stratified Cross-Validation (50 folds)**, verified our final V6/V7 conclusions on an **additional independent unseen seed (`seed=2026`, 100 total folds)**, and ran **domain-shift stress tests** simulating the unseen `STUDYTYPE = 1` clinical-trial test population.

- **Phase 3 Baseline** (`28` clinical features, Ridge Cox): **`0.62067 ± 0.02186`**
- **V5 — Best Public Leaderboard (`0.71`)**: Non-PH Log-Logistic + Log-Normal AFT ensemble on `TI-223f` — **`0.64634 ± 0.02095`** (`Δ = +0.02567` vs baseline)
- **V7 — Best 100-Fold CV (`ST2 = 0.65104`, `ST1 = 0.64713`)**: Per-study routed `TI-229f` (`60L/40T`) for `STUDYTYPE = 1` and `GOLD-137f` Linear + `TI-229f` Tree (`70L/30T`) for `STUDYTYPE = 2` — Public LB **`0.70`** (2-decimal rounding)

---

## Phase 1 — Data Audit Findings (Aggregate Only)

| Check | Result | Action Taken |
|---|---|---|
| Shapes | `train.csv`: `1,146 × 295`, visible synthetic `test.csv`: `6 × 293` | Dynamic path & column alignment |
| Target | `PROGRESS = 1`: `606` (`52.88%`), `0`: `540`; `PROGRESSDAY`: `100..2515` | Stratified 10×5 CV on `PROGRESS` |
| Event / censored median | Event: `556` days (IQR `293–917`); Censored: `1425` days (IQR `577–1782`) | Exact right-censored AFT & Breslow/Efron Cox |
| Records after Day 99 | **0** across all 8 side tables (`VS, ECOG, ECG, QS1, QS2, PriorMED, PriorRAD, PriorSUR`) | No post-landmark leakage |
| Duplicates | `0` duplicate `USUBJID` or exact duplicate rows | Clean |
| All-zero train columns | **60 exact**: `SAEHLG_{10,29,37}`, 56 `CMATC_*`, and `THERAPY5` | Excluded from training |
| Structural missingness | `CTCCOUNT = 0` (`775`) & `MHCOUNT = 0` (`228`) map 1:1 to NaN breakdowns; `SAECOUNT = 0` (`974`) + `15` uncoded SAEs | Structural zeros filled with `0` |
| ECG physics check | `QTCFTIME = QTINTERV / (RRINTERV/1000)^(1/3)` (max err `0.04999`); `RRINTERV ≈ 60000 / EGHEARTRAT` (median err `2.93 ms`) | Recovered `QTCF` on **494/644 missing rows (77%)**, `STUDYTYPE = 1` safe |
| Quarantined columns | `QRSINTERV`, `PRINTERV` (missing in `STUDYTYPE = 1`); visit counts (`VS_n..QS2_n`, univariate C ≈ `0.493–0.514`) | Excluded from final models |
| QoL score polarity | `SCORE1, SCORE2, SCORE5` higher = better (C ≈ `0.457–0.463`); `SCORE3, SCORE4` higher = worse (C ≈ `0.529–0.531`) | Sign-aligned `qs_func`, `qs_symp`, `qs_risk_idx` composites |

### Event Fraction by Follow-Up Time (`PROGRESSDAY`, 200-Day Bins)

| Interval (days) | Events (`PROGRESS = 1`) | Censored (`PROGRESS = 0`) | Event Fraction |
|---|---:|---:|---:|
| `[100, 300)` | `154` | `81` | `0.66` |
| `[300, 500)` | `119` | `42` | `0.74` |
| `[500, 700)` | `100` | `35` | `0.74` |
| `[700, 900)` | `75` | `30` | `0.71` |
| `[900, 1100)` | `53` | `27` | `0.66` |
| `[1100, 1300)` | `52` | `19` | `0.73` |
| `[1300, 1500)` | `24` | `72` | `0.25` |
| `[1500, 1700)` | `15` | `76` | `0.16` |
| `[1700, 1900)` | `10` | `59` | `0.14` |
| `[1900, 2100)` | `4` | `61` | `0.06` |
| `[2100, 2300)` | `0` | `25` | `0.00` |
| `[2300, 2500)` | `0` | `12` | `0.00` |

*Total: `606` events + `539` censored in `[100, 2500)` + `1` censored observation at Day `2515` = `1,146` training patients.*

---

## Experiment Log (10×5 Repeated Stratified CV = 50 Folds; Unseen `seed=2026` Where Noted)

| ID | Description | CV Mean (`seed=42`) | Unseen CV (`seed=2026`) | CV Std | Min–Max | Public LB |
|---|---|---:|---:|---:|---|---:|
| `BASE` | `base_clinical` (28f), Ridge Cox (`l2=0.05`) | `0.62067` | — | `0.02186` | `0.5547–0.6626` | — |
| `AB-1` | `BASE (l2=1.0)` + `prior_therapy` | `0.63066` | — | `0.02552` | `0.5725–0.6830` | — |
| `AB-2` | `BASE (l2=1.0)` + `ecog_longitudinal` | `0.62389` | — | `0.02258` | `0.5542–0.6740` | — |
| `AB-3` | `BASE (l2=1.0)` + raw `vs_longitudinal` (83f) | `0.61156` | — | `0.02084` | `0.5602–0.6575` | — |
| `AB-4` | `BASE (l2=1.0)` + raw `ecg_safe` (47f) | `0.60974` | — | `0.01916` | `0.5607–0.6439` | — |
| `AB-5` | `BASE (l2=1.0)` + raw `ecg_qrs_pr` (18f) | `0.61406` | — | `0.02016` | `0.5498–0.6518` | — |
| `AB-6` | `BASE (l2=1.0)` + `safety_soc (prev>=20)` | `0.60973` | — | `0.02062` | `0.5552–0.6565` | — |
| `AB-7` | `BASE (l2=1.0)` + `safety_hlg (prev>=20)` | `0.60832` | — | `0.02114` | `0.5547–0.6413` | — |
| `AB-8` | `BASE (l2=1.0)` + `schedule_counts` (21f) | `0.61329` | — | `0.02003` | `0.5505–0.6562` | — |
| `CUR-C` | Compact `base` + `prior+TFI` + `ecog_traj` (`l2=0.5`) | `0.63650` | — | `0.02500` | `0.5847–0.6980` | — |
| `CUR-J` | `CUR-C` + `safety_burden` (`l2=0.5`) | `0.63766` | — | `0.02354` | `0.5809–0.6954` | — |
| `PICK-B` | `RidgeCox + ElasticNetCox` (shift-robust) | `0.63879` | — | `0.02020` | `0.5881–0.6844` | — |
| `V1` | 6-model Cox/AFT rank-avg (`123f`) | `0.64182` | — | `0.02157` | `0.5899–0.6880` | `0.70` (Rank `2589`) |
| `V3` | V2 `209f` (`PTMEDSTARTDAY`, `RADIOSTARTDAY`) + `SmoothRankCox` + `GBDT+SOC` | `0.64315` | — | `0.02122` | `0.5930–0.6884` | `0.70` (Rank `2433`) |
| `V4` | Per-study routed `223f` Trial-Invariant (`ST1`) + `65/35` blend (`ST2`) | `0.64392` | — | `0.02112` | `0.5980–0.6902` | `0.70` |
| **`V5`** | **Non-PH AFT (`LogLog + LogNorm`) + GBDT AFT + XGB/CB on `TI-223f` (`ST2` `85/15`)** | **`0.64634`** | `0.64591`* | `0.02095` | `0.6032–0.6913` | **`0.71` (Best LB)** |
| `V6` | Dual-View `GOLD-137f` (pruned `VS/QS/windows`) + `TI-223f` hedge | `0.64986`† | `0.65019`† | `0.02275` | `0.6065–0.7050` | `0.70` |
| `V7-ST1` | `TI-229f` (keeps `VS/QS/ECG/windows/prior_rad` + `v6_pr_extra`), strict `60L/40T` | `0.64662` | `0.64763` | `0.02106` | `0.6032–0.7005` | `0.70` (combined) |
| `V7-ST2` | `GOLD-137f` Linear + `TI-229f` Tree, strict `70L/30T` | **`0.65086`** | **`0.65122`** | `0.02278` | `0.6021–0.7048` | `0.70` (combined) |

*\*`0.64591` is single `V5 EN-LogLogAFT (223f)` on unseen `seed=2026`. †`V6` recorded CV (`0.64986 / 0.65019`) included `DeepAFT` (`0.6145`), which was removed from the shipped `v6_dual_view_gold_aft.ipynb`.*

*Note: single-group ablations `AB-1..AB-8` are paired against `BASE (l2=1.0) = 0.61770`.*

---

## Domain-Shift Stress Tests (Phase 7)

| Stress Test | Pick B (Shift-Robust) | V1 Ensemble (5-mod) | Interpretation |
|---|---|---|---|
| **S1: Mask ECG QRS/PR** (exact `STUDYTYPE = 1`) | `0.63838 → 0.63838` (`Δ = 0.00000`) | `0.64189 → 0.64189` (`Δ = 0.00000`) | Completely immune |
| **S2: Thin 50% post-baseline visits** | `0.63838 → 0.63950` (`Δ = +0.00112`) | `0.64189 → 0.64279` (`Δ = +0.00091`) | Resilient (no schedule-count bias) |
| **S3: Hide 40% PriorMED/RAD/SUR tables** | `0.63838 → 0.62250` (`Δ = -0.01588`) | `0.64189 → 0.62444` (`Δ = -0.01744`) | Still beats clean baseline (`0.62067`) |
| **S4: Train `THERAPY2` → Eval `THERAPY1`** | `0.6649` | **`0.6708`** | Strong cross-arm transfer |
| **S4: Train `THERAPY1` → Eval `THERAPY2`** | `0.6254` | **`0.6302`** | Strong cross-arm transfer |

---

## Top 10 Most Stable Predictors (Association, Not Causation)

From standardized `ElasticNetCox` coefficients averaged across all 50 CV folds:

1. `METALOC4` (`+0.1142`, **100%** folds) — higher risk.
2. `liver_x_n_sites` (`+0.0726`, **100%** folds) — engineered interaction: metastatic burden amplified by `METALOC4`.
3. `HISTGRAD` (`+0.0702`, **100%** folds) — higher tumor grade → higher risk.
4. `pr_last_end_day` (`+0.0565`, **100%** folds) — more recent prior radiation → shorter interval → higher risk.
5. `AGEGROUP` (`-0.0494`, **100%** folds) — younger age group → higher risk.
6. `META` (`+0.0459`, **98%** folds) — metastatic disease → higher risk.
7. `RECSTATUS2` (`-0.0434`, **98%** folds) — receptor positivity → lower risk.
8. `log_CMCOUNT` (`+0.0430`, **100%** folds) — higher concomitant medication burden → higher risk.
9. `STAGEINITDAY` (`+0.0420`, **100%** folds) — shorter time from initial diagnosis → higher risk.
10. `ecog_ECOG_max` (`+0.0416`, **100%** folds) & `ecog_worsened` (`+0.0306`, **80%** folds) — early ECOG deterioration by Day 99 → higher risk.

---

## Reproducing Locally

1. Place competition files inside `data/` (gitignored — never commit competition data).
2. Install dependencies via `pip install -r requirements.txt`.
3. Run scripts in `experiments/` (e.g. `python experiments/run_ablation.py`, `python experiments/lab_v7_verify.py`) or upload any notebook in `notebooks/` to Kaggle with **Internet OFF**.
