"""Check the reader workflow without loading weights or running a full search."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts import run
from scripts.config import ROOT
from scripts.impute import prepare_input
from scripts.psi import estimate_risk, psi


class MeanRegressor:
    """Make fold predictions depend only on the labels supplied to fit."""

    def __init__(self, **options):
        pass

    def fit(self, inputs, labels):
        self.mean = labels.mean()

    def predict(self, inputs):
        return np.full(len(inputs), self.mean)


def example_bits(structures):
    valid = structures.ne("invalid").to_numpy()
    return valid, np.arange(valid.sum())[:, None]


class TestUserTable(unittest.TestCase):
    @patch("scripts.impute.fingerprints", example_bits)
    def test_published_formula_skips_search(self):
        path = ROOT / "data/demo_properties.csv"
        n = len(run.read_table(path))
        with (
            TemporaryDirectory() as directory,
            patch.object(run, "WORK", Path(directory)),
            patch.object(run, "verify_checkpoint"),
            patch.object(run, "default_device", return_value="cpu"),
            patch.object(run, "fit_formula") as fit,
            patch.dict(
                sys.modules, tabpfn=SimpleNamespace(TabPFNRegressor=MeanRegressor)
            ),
            patch(
                "scripts.risk_features.neighbors",
                return_value=(np.linspace(0, 1, n), np.zeros(n)),
            ),
            redirect_stdout(io.StringIO()),
        ):
            output = run.run(path, ["Tg_K"], published_formula=True)
            fit.assert_not_called()
            scores = pd.read_csv(output / "imputed_psi.csv")
            stored = json.loads(
                (output / "selected_formula.json").read_text(encoding="utf-8")
            )
            self.assertEqual(stored["source"], "PolyDB")
            self.assertEqual(len(scores), 30)
            expected = estimate_risk(scores.e, scores.s, scores.D)
            np.testing.assert_allclose(scores.risk, expected)
            np.testing.assert_allclose(scores.psi, psi(expected))

    @patch("scripts.impute.fingerprints", example_bits)
    def test_group_and_single_target(self):
        table = pd.read_csv(ROOT / "data/demo_properties.csv")
        _, _, _, targets, _ = prepare_input(table)
        self.assertEqual(targets, {"Tg_K": ["Td_K"], "Td_K": ["Tg_K"]})
        table.columns = ["smiles", "Tg", "Td"]
        _, _, split, targets, _ = prepare_input(table, ["Tg"])
        self.assertEqual(targets, {"Tg": []})
        np.testing.assert_array_equal(split == "unused", table.Tg.isna())
        with self.assertRaisesRegex(ValueError, "Missing property"):
            prepare_input(table, ["unknown"])
        with self.assertRaisesRegex(ValueError, "100 measurements"):
            prepare_input(table.iloc[:50], ["Tg"])
        table["Td"] = 1
        with self.assertRaisesRegex(ValueError, "nonzero variance"):
            prepare_input(table, ["Tg", "Td"])

    def test_duplicate_header(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            path.write_text("smiles,Tg,Tg\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                run.read_table(path)

    @patch("scripts.impute.fingerprints", example_bits)
    @patch("scripts.run.verify_checkpoint")
    def test_only_blanks_are_filled_with_the_local_formula(self, verify):
        # Stand in for the numerical optimizer. A known formula lets us check
        # that no coefficient from the published model entered these scores.
        formula = {
            "id": 7,
            "equation": "0.5 + 2*D",
            "expressions": ["D"],
            "coefficients": [2.0],
            "intercept": 0.5,
            "certificate": "test",
        }
        search = Mock(return_value=(formula, [], {}))
        modules = {
            "tabpfn": SimpleNamespace(TabPFNRegressor=MeanRegressor),
            "scripts.sisso.search": SimpleNamespace(search=search),
        }
        source = run.read_table(ROOT / "data/demo_properties.csv")
        source.columns = ["smiles", "Tg", "Td"]
        source["sample"] = [f"{i:04d}" for i in source.index]
        source.loc[1, "smiles"] = "invalid"
        source.loc[2, ["Tg", "Td"]] = ""
        source.loc[3, "Tg"] = "320.000"
        n_valid = len(source) - 1
        with (
            TemporaryDirectory() as directory,
            patch.object(run, "WORK", Path(directory)),
            patch.object(run, "default_device", return_value="cpu") as check_device,
            patch.dict(sys.modules, modules),
            patch(
                "scripts.risk_features.neighbors",
                return_value=(np.full(n_valid, 0.25), np.zeros(n_valid)),
            ),
            redirect_stdout(io.StringIO()),
        ):
            path = Path(directory) / "input.csv"
            source.to_csv(path, index=False)
            output = run.run(path, ["Tg", "Td"])
            check_device.assert_called_once()
            verify.assert_called_once()
            pd.testing.assert_frame_equal(run.read_table(path), source)
            completed = run.read_table(output / "completed.csv")
            scores = pd.read_csv(output / "imputed_psi.csv")
            oof = pd.read_csv(output / "oof_predictions.csv")
            metrics = pd.read_csv(output / "metrics.csv")
            stored = json.loads(
                (output / "selected_formula.json").read_text(encoding="utf-8")
            )
        self.assertEqual(stored, formula)
        train, validation = search.call_args.args
        self.assertEqual(set(train.split), {"train"})
        self.assertEqual(set(validation.split), {"validation"})
        self.assertTrue(set(train.smiles).isdisjoint(validation.smiles))
        self.assertTrue(train.a.notna().all() and validation.a.notna().all())
        self.assertEqual(metrics.test_n.sum(), (oof.split == "test").sum())
        self.assertEqual(len(oof), len(train) + len(validation) + metrics.test_n.sum())
        self.assertEqual(len(oof) + len(scores), 2 * n_valid)
        np.testing.assert_allclose(scores.psi, 0.5)
        expected = source.copy()
        for row in scores.itertuples():
            index = source.index[source.smiles == row.smiles].item()
            self.assertEqual(source.at[index, row.property], "")
            self.assertAlmostEqual(float(completed.at[index, row.property]), row.y_pred)
            expected.at[index, row.property] = completed.at[index, row.property]
        pd.testing.assert_frame_equal(completed, expected)
        self.assertTrue(
            completed.loc[completed.smiles != "invalid", ["Tg", "Td"]]
            .ne("")
            .all()
            .all()
        )
