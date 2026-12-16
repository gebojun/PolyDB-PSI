"""Check the published aggregates and calculation rules using synthetic examples and summary tables."""

import hashlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts import download_tabpfn
from scripts.config import (
    AUXILIARY_COLUMNS,
    MIN_OBSERVED,
    PSI_FORMULA,
    RESULTS,
    ROOT,
    SCOPE,
    SEEDS,
    default_device,
)
from scripts.impute import cross_fit
from scripts.psi import coverage_counts, estimate_risk, local_risk, psi, tiers
from scripts.sisso.__main__ import candidate_formulas
from scripts.sisso.descriptors import library
from scripts.sisso.refit_coefficients import (
    inner_training_statistics,
    normalize_inner_split,
)
from scripts.validate_psi import retention


class ReleaseTests(unittest.TestCase):
    def test_synthetic_example_uses_two_eligible_targets(self):
        table = pd.read_csv(ROOT / "data/demo_properties.csv")
        self.assertEqual(list(table), ["smiles", "Tg_K", "Td_K"])
        self.assertEqual(len(table), 150)
        self.assertEqual(table.smiles.nunique(), 150)
        for target in ["Tg_K", "Td_K"]:
            self.assertIn(target, AUXILIARY_COLUMNS)
            self.assertEqual(table[target].count(), 120)
            self.assertGreaterEqual(table[target].count(), MIN_OBSERVED)
            self.assertGreater(table[target].std(), 0)

    def test_default_device(self):
        torch = Mock()
        with patch.dict("sys.modules", torch=torch):
            torch.cuda.is_available.return_value = False
            self.assertEqual(default_device(), "cpu")
            torch.cuda.is_available.return_value = True
            self.assertEqual(default_device(), "cuda")

    def test_download_verifies_bytes_and_preserves_existing_files(self):
        # Simulate a truncated transfer followed by a complete one, without network access.
        payload = b"test checkpoint"
        with (
            TemporaryDirectory() as directory,
            patch.object(
                download_tabpfn, "CHECKSUM", hashlib.sha256(payload).hexdigest()
            ),
            patch.object(download_tabpfn, "urlopen") as fetch,
        ):
            path = Path(directory) / "models/model.ckpt"
            fetch.side_effect = [io.BytesIO(payload[:2]), io.BytesIO(payload)]
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download_tabpfn.download(path)
            self.assertEqual(list(path.parent.iterdir()), [])
            download_tabpfn.download(path)
            self.assertEqual(path.read_bytes(), payload)
            download_tabpfn.download(path)
            path.write_bytes(b"different model")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download_tabpfn.download(path)
            self.assertEqual(path.read_bytes(), b"different model")
            self.assertEqual(fetch.call_count, 2)

    def test_folds_exclude_each_measured_query(self):
        # Encode the row number in a test feature. A lightweight stand-in
        # can then detect any row that appears in both fit and predict.
        class FoldCheck:
            def fit(self, inputs, labels):
                self.training = set(inputs[:, 0])

            def predict(self, inputs):
                if self.training.intersection(inputs[:, 0]):
                    raise AssertionError("A training row was used for OOF prediction")
                return inputs[:, 0]

        for target, auxiliary in AUXILIARY_COLUMNS.items():
            self.assertNotIn(target, auxiliary)
        ids = np.arange(20)
        table = pd.DataFrame({"smiles": ids.astype(str), "target": ids.astype(float)})
        table.loc[[0, 7, 19], "target"] = np.nan
        predictions, folds = cross_fit(table, ids[:, None], "target", [], FoldCheck())
        # This includes the three missing cells and all five repeats.
        np.testing.assert_array_equal(
            predictions, np.tile(ids[:, None], (1, len(SEEDS)))
        )
        self.assertTrue((folds >= 0).all())

    def test_retention_ranks_by_increasing_risk(self):
        error = np.arange(1, 11, dtype=float)
        risk = error[::-1]
        curve = retention(error, risk)
        self.assertEqual(curve[0], 10.0)
        self.assertEqual(curve[-1], error.mean())
        np.testing.assert_allclose(retention(error, None), error.mean())

    def test_only_missing_cells_contribute_to_coverage(self):
        scored = pd.DataFrame(
            {
                "property": ["Tg_K"] * 4,
                "split": ["train", "test", "missing", "missing"],
                "tier": ["high", "high", "mid", "low"],
            }
        )
        self.assertEqual(
            coverage_counts(scored),
            {
                "property": "Tg_K",
                "category": "thermal",
                "observed_n": 2,
                "high": 0,
                "mid": 1,
                "low": 1,
            },
        )

    def test_symbolic_terms_match_psi_formula(self):
        # The search considers f and zpred, but the PSI formula uses only e, s and D.
        inputs = pd.DataFrame(
            {
                "e": [0.1, 0.6],
                "s": [0.4, 0.3],
                "D": [0.0, 1.0],
                "f": [0.3, 0.7],
                "zpred": [-2.0, 1.0],
            }
        )
        formula = json.loads(PSI_FORMULA.read_text(encoding="utf-8"))
        expected = estimate_risk(inputs.e, inputs.s, inputs.D)
        np.testing.assert_allclose(local_risk(inputs, formula), expected)
        np.testing.assert_allclose(
            local_risk(inputs.assign(f=0, zpred=0), formula), expected
        )

    def test_inner_scaling_uses_fit_statistics(self):
        # A change in units must preserve both physical quantities.
        fit = pd.DataFrame(
            {"property": ["p"] * 3, "y_true": [0, 40, 80], "y_pred": [1, 42, 83]}
        )
        hold = pd.DataFrame(
            {
                "property": ["p"],
                "y_true": [100],
                "y_pred": [60],
                "s": [0.20],
                "f": [0.10],
                "sd_train": [50.0],
            }
        )
        stats = inner_training_statistics(fit)
        normalized = normalize_inner_split(hold, stats)
        self.assertEqual(normalized.sd_train.iloc[0], 40)
        self.assertEqual(normalized.s.iloc[0], 0.25)
        self.assertEqual(normalized.f.iloc[0], 0.125)
        self.assertEqual(hold.sd_train.iloc[0], 50)
        repeated = normalize_inner_split(normalized, stats)
        pd.testing.assert_frame_equal(repeated, normalized)
        altered = normalize_inner_split(hold.assign(y_true=-1000), stats)
        for col in ["e", "s", "f", "zpred", "sd_train"]:
            pd.testing.assert_series_equal(altered[col], normalized[col])

    def test_candidate_table_matches_public_columns(self):
        published = pd.read_csv(RESULTS / "sisso/candidate_formulas.csv")
        control = published.family == "variance_control"
        shortlist = published.loc[~control]
        self.assertEqual(len(shortlist), 108)
        self.assertTrue(shortlist.equation.is_unique)
        self.assertEqual(published.loc[control, "id"].tolist(), [108])
        self.assertEqual(
            published.loc[control, "equation"].item(),
            shortlist.loc[shortlist.id == 23, "equation"].item(),
        )
        self.assertTrue(published.id.is_unique)
        sample = published.iloc[0]
        model = {
            key: sample[key]
            for key in ("id", "family", "terms", "complexity", "equation")
        }
        model["train"] = {
            "mse": sample.train_mse,
            "coverage_error": sample.train_retention,
        }
        model["validation"] = {
            "coverage_error": sample.validation_retention,
            "rho": sample.validation_spearman,
            "worst_relative_excess": sample.worst_relative_excess,
        }
        pd.testing.assert_frame_equal(candidate_formulas([model]), published.head(1))

    def test_formula(self):
        formula = json.loads(PSI_FORMULA.read_text(encoding="utf-8"))
        candidates = pd.read_csv(RESULTS / "sisso/candidate_formulas.csv")
        best = candidates.sort_values(["validation_retention", "complexity"]).iloc[0]
        self.assertEqual(best.id, formula["id"])
        items = library()
        self.assertEqual(len(items), 102)
        ids = formula["certificate"]["ids"][1:]
        self.assertEqual(formula["expressions"], [items[i - 1]["expr"] for i in ids])
        a, b, c = formula["coefficients"]
        # Minimum of intercept + a*x^2 + b*x with x=sqrt(D).
        self.assertGreater(a, 0)
        self.assertGreaterEqual(c, 0)
        self.assertGreaterEqual(formula["intercept"] - b * b / (4 * a), 0)
        self.assertEqual(
            float(psi(estimate_risk(0, 0, 0))), 1 / (1 + formula["intercept"])
        )
        self.assertEqual(
            tiers(np.array([0, 0.6, 0.75, 1])).tolist(), ["low", "mid", "high", "high"]
        )

    def test_scope_and_coverage(self):
        performance = pd.read_csv(
            RESULTS / "tabpfn/oof_metrics_by_property.csv"
        ).set_index("property")
        coverage = (
            pd.read_csv(RESULTS / "psi/support_tier_counts.csv")
            .set_index("property")
            .loc[performance.index]
        )
        self.assertEqual(set(performance.index), set(SCOPE["targets"]))
        self.assertEqual(len(performance), 43)
        np.testing.assert_array_equal(performance.n_observed, coverage.observed_n)
        np.testing.assert_array_equal(
            performance.n_missing, coverage[["high", "mid", "low"]].sum(axis=1)
        )
        self.assertEqual(performance.n_missing.sum(), 1356435)
        counts = pd.read_csv(RESULTS / "psi/risk_metrics_by_split.csv").observations
        self.assertEqual(counts.sum(), performance.n_observed.sum())

    def test_validation(self):
        rho = pd.read_csv(RESULTS / "psi/error_correlations.csv")
        self.assertCountEqual(rho["property"], SCOPE["targets"].keys())
        errors = pd.read_csv(RESULTS / "psi/retention_curves.csv").pivot(
            index="coverage", columns="method", values="mean_error"
        )
        self.assertEqual(errors.shape, (10, 8))
        self.assertAlmostEqual(errors.loc[10, "PSI"], 0.08349, places=5)
        self.assertAlmostEqual(rho.rho_error_psi.median(), -0.504, places=3)
        self.assertFalse(errors.isna().any().any())
        np.testing.assert_allclose(errors.loc[100], errors.Random.iloc[0])
        self.assertEqual(errors.Random.nunique(), 1)
