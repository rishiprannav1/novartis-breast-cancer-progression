"""
Standalone unit tests verifying metric correctness, survival model behavior,
defensive feature engineering, and ECG Fridericia physics recovery.
Uses synthetic data only — zero competition data required.
"""
import unittest
import numpy as np
import pandas as pd

from src.pipeline_core import concordance_index, RidgeCox, apply_stress_mask
from src.features import build_feature_groups


class TestSurvivalPipeline(unittest.TestCase):
    def test_concordance_index_exact_cases(self):
        t = np.array([10.0, 20.0, 30.0, 40.0])
        e = np.array([1, 1, 1, 1])
        self.assertAlmostEqual(concordance_index(t, [4, 3, 2, 1], e), 1.0, places=12)
        self.assertAlmostEqual(concordance_index(t, [1, 2, 3, 4], e), 0.0, places=12)
        self.assertAlmostEqual(concordance_index(t, [2, 2, 2, 2], e), 0.5, places=12)

    def test_concordance_index_right_censoring(self):
        # Event at 10 (risk 6) vs later 15(5), 20(1), 25(2): all 3 permissible pairs concordant.
        # Censored at 15 (risk 5) vs event at 25 (risk 2): NOT permissible (t_cen < t_ev).
        t = np.array([10.0, 15.0, 20.0, 25.0])
        e = np.array([1, 0, 0, 1])
        r = np.array([6.0, 5.0, 1.0, 2.0])
        self.assertAlmostEqual(concordance_index(t, r, e), 1.0, places=12)

    def test_ridge_cox_synthetic_recovery_and_all_nan_col(self):
        rng = np.random.default_rng(42)
        n = 300
        X = rng.normal(size=(n, 5))
        true_beta = np.array([1.2, -0.8, 0.4, 0.0, 0.0])
        rate = np.exp(X @ true_beta)
        t = rng.exponential(100.0 / rate) + 100.0
        c = rng.uniform(120.0, 500.0, size=n)
        obs_t = np.minimum(t, c)
        obs_e = (t <= c).astype(int)

        # Inject an all-NaN column to verify defensive handling
        X_with_nan = np.column_stack([X, np.full(n, np.nan)])
        model = RidgeCox(l2=0.1).fit(X_with_nan[:220], obs_t[:220], obs_e[:220])
        pred = model.predict_risk(X_with_nan[220:])
        self.assertTrue(np.isfinite(pred).all())
        ci = concordance_index(obs_t[220:], pred, obs_e[220:])
        self.assertGreater(ci, 0.68)

    def test_features_empty_tables_and_unseen_categories(self):
        main_df = pd.DataFrame({
            "USUBJID": ["SUBJ_A", "SUBJ_B"],
            "STUDYTYPE": [1, 2],
            "ETHNIC": [999, 1],
            "MENOSTAT": [2, np.nan],
            "AGEGROUP": [99, 2],
            "STAGEINIT": [8, 3],
            "STAGEINITDAY": [-500.0, -1200.0],
            "STAGEBSL": [8, 8],
            "META": [1, 0],
            "LOC": [1, 1],
            "METALOC1": [0, 0],
            "METALOC2": [1, 0],
            "METALOC3": [0, 0],
            "METALOC4": [1, 0],
            "METALOC5": [0, 0],
            "METALOC6": [0, 0],
            "RECSTATUS1": [0, np.nan],
            "RECSTATUS2": [1, 0],
            "RECSTATUS3": [1, 1],
            "HISTGRAD": [999, 2],
            "AEACNRIB": [np.nan, 1],
            "SAECOUNT": [0, 1],
            "CTCCOUNT": [0, 2],
            "MHCOUNT": [1, 0],
            "CMCOUNT": [2, 0],
            "THERAPY1": [0, 1],
            "THERAPY2": [1, 0],
            "THERAPY3": [0, 0],
            "THERAPY4": [0, 0],
        })
        empty_sides = {k: pd.DataFrame(columns=["USUBJID"]) for k in
                       ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
        groups = build_feature_groups(main_df, empty_sides)
        for name, df in groups.items():
            self.assertEqual(len(df), 2, f"Row mismatch in group {name}")
            self.assertFalse(np.isinf(df.to_numpy(dtype=float)).any(), f"Inf found in group {name}")

    def test_ecg_fridericia_qtcf_recovery(self):
        main_df = pd.DataFrame({
            "USUBJID": ["SUBJ_A"],
            "STAGEINITDAY": [-400.0],
            "AGEGROUP": [2],
        })
        # HR=60 -> RR=1000 ms -> QTcF = QT / 1^(1/3) = QT exactly!
        ecg = pd.DataFrame({
            "USUBJID": ["SUBJ_A"],
            "ECGDAY": [0.0],
            "QTCFTIME": [np.nan],
            "QTINTERV": [420.0],
            "QTINTERCAT": [1.0],
            "RRINTERV": [np.nan],
            "EGHEARTRAT": [60.0],
            "QRSINTERV": [np.nan],
            "PRINTERV": [np.nan],
        })
        sides = {k: pd.DataFrame(columns=["USUBJID"]) for k in
                 ["VS", "ECOG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
        sides["ECG"] = ecg
        groups = build_feature_groups(main_df, sides)
        self.assertAlmostEqual(groups["ecg_safe"]["ecg_QTCF_REC_first"].iloc[0], 420.0, places=6)

    def test_stress_mask_qrs_pr(self):
        ecg = pd.DataFrame({"USUBJID": ["A", "B"], "ECGDAY": [0, 14], "QRSINTERV": [90, 95], "PRINTERV": [150, 160]})
        sides = {k: pd.DataFrame(columns=["USUBJID"]) for k in
                 ["VS", "ECOG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]}
        sides["ECG"] = ecg
        masked = apply_stress_mask(sides, ["A", "B"], "mask_ecg_qrs_pr", seed=0)
        self.assertTrue(masked["ECG"]["QRSINTERV"].isna().all())
        self.assertTrue(masked["ECG"]["PRINTERV"].isna().all())


if __name__ == "__main__":
    unittest.main()
