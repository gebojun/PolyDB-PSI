"""Stage 1. Repeated TabPFN cross-fitting and risk inputs, one property at a time."""

import argparse
import hashlib
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from .config import (
    AUXILIARY_COLUMNS,
    CHECKPOINT,
    FOLDS,
    MIN_OBSERVED,
    OOF_METRICS,
    ROOT,
    SCOPE,
    SEEDS,
    TABPFN_VERSION,
    WORK,
    default_device,
)
from .download_tabpfn import check_weights
from .risk_features import fingerprints, polymer_split, risk_inputs


def verify_checkpoint():
    """Check the exact model bytes and Python package before fitting any folds."""
    check_weights(CHECKPOINT)
    if version("tabpfn") != TABPFN_VERSION:
        raise RuntimeError(
            f"The paper used tabpfn=={TABPFN_VERSION}. See environment.yaml."
        )


def missing_folds(smiles, target, seed):
    """Choose one of the five fitted models per missing cell and repeat.

    Missing rows have no held-out fold of their own. Hashing the structure,
    target and seed gives them the same number of predictions as measured rows.
    """

    def fold(value):
        digest = hashlib.sha256(f"{value}|{target}|{seed}".encode()).digest()
        return int.from_bytes(digest[:8], "big") % FOLDS

    return np.array([fold(value) for value in smiles], dtype=int)


def fold_inputs(bits, auxiliary_values, training_rows):
    """Choose useful predictors using only this fold's measured training rows."""
    training = pd.DataFrame(auxiliary_values[training_rows])
    # Keep all 167 fingerprint bits. Drop empty or constant auxiliary columns
    # and leave missing entries in the retained columns for TabPFN to handle.
    keep = (training.notna().any() & training.std(ddof=1).ne(0)).to_numpy()
    return np.column_stack([bits, auxiliary_values[:, keep]]).astype(np.float32)


def cross_fit(table, bits, target, auxiliary, model):
    """Return predictions and model fold IDs, each indexed by [polymer, repeat].

    Within a repeat, a model sees four folds of measurements. It predicts
    the remaining measured fold and the missing cells assigned to it.
    """
    if target in auxiliary:
        raise ValueError(f"{target} cannot be its own predictor")
    measurements = table[target].to_numpy(float)
    observed = np.flatnonzero(np.isfinite(measurements))
    missing = np.flatnonzero(np.isnan(measurements))
    auxiliary_values = table[auxiliary].to_numpy(float)
    predictions = np.full((len(table), len(SEEDS)), np.nan)
    fold_ids = np.full(predictions.shape, -1, dtype=np.int16)

    for repeat, seed in enumerate(SEEDS):
        fold_ids[missing, repeat] = missing_folds(
            table.smiles.iloc[missing], target, seed
        )
        splitter = KFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for fold_id, (fit_positions, held_positions) in enumerate(
            splitter.split(observed)
        ):
            # KFold indexes the measured subset. Map back to the full table
            # before looking up fingerprints or assigning predictions.
            training_rows = observed[fit_positions]
            held_rows = observed[held_positions]
            fold_ids[held_rows, repeat] = fold_id

            inputs = fold_inputs(bits, auxiliary_values, training_rows)
            model.fit(
                inputs[training_rows], measurements[training_rows].astype(np.float32)
            )
            predictions[held_rows, repeat] = np.asarray(
                model.predict(inputs[held_rows])
            ).reshape(-1)

            assigned = missing[fold_ids[missing, repeat] == fold_id]
            if len(assigned):
                predictions[assigned, repeat] = np.asarray(
                    model.predict(inputs[assigned])
                ).reshape(-1)

    if (fold_ids < 0).any() or not np.isfinite(predictions).all():
        raise ValueError(f"Incomplete predictions for {target}")
    return predictions, fold_ids


def performance(target, measurements, predictions):
    """Report OOF accuracy for all measured cells of a single property.

    This descriptive NRMSE uses all observed measurements. The risk feature
    e uses only the secondary training partition (see risk_features.risk_inputs).
    """
    observed = np.isfinite(measurements)
    truth = measurements[observed]
    mean_prediction = predictions[observed].mean(axis=1)
    residual = mean_prediction - truth
    rmse = np.sqrt(np.mean(residual**2))
    return {
        "property": target,
        "category": SCOPE["targets"].get(target, "custom"),
        "n_observed": len(truth),
        "n_missing": len(measurements) - len(truth),
        "oof_rmse": rmse,
        "oof_mae": np.abs(residual).mean(),
        "oof_r2": r2_score(truth, mean_prediction),
        "oof_nrmse": rmse / truth.std(ddof=1),
    }


def prepare_input(table, properties=None):
    """Resolve eligible targets and predictors, retaining a map to the input rows."""
    if "smiles" not in table or table.smiles.isna().any():
        raise ValueError("One nonempty, unique smiles string is required per polymer.")
    structures = table.smiles.astype(str).str.strip()
    if structures.eq("").any() or not structures.is_unique:
        raise ValueError("One nonempty, unique smiles string is required per polymer.")
    if properties is None:
        groups = AUXILIARY_COLUMNS
        columns = set(SCOPE["split_properties"]) | {
            name for group in groups.values() for name in group
        }
    else:
        if "smiles" in properties or len(set(properties)) != len(properties):
            raise ValueError("List each numeric property once, excluding smiles.")
        unknown = set(properties).difference(table.columns)
        if unknown:
            raise ValueError(f"Missing property columns: {sorted(unknown)}")
        # A user-specified group shares only the other measured properties.
        groups = {
            target: [other for other in properties if other != target]
            for target in properties
        }
        columns = set(properties)

    valid, bits = fingerprints(table.smiles)
    table = table.loc[valid].reset_index(drop=True)
    for col in sorted(columns.intersection(table.columns)):
        try:
            table[col] = pd.to_numeric(table[col], errors="raise").astype(float)
        except ValueError as error:
            raise ValueError(f"Expected numbers or blank cells in {col}") from error
        if np.isinf(table[col]).any():
            raise ValueError(f"Infinite value in {col}")
    targets = {
        target: [name for name in group if name in table]
        for target, group in groups.items()
        if target in table
        and table[target].count() >= MIN_OBSERVED
        and table[target].std() > 0
    }
    skipped = [name for name in groups if name in table and name not in targets]
    if skipped:
        message = (
            f"{', '.join(skipped)} require at least {MIN_OBSERVED} measurements "
            "on valid structures and nonzero variance."
        )
        if properties is not None:
            raise ValueError(message)
        print(f"Skipped targets. {message}", flush=True)
    if not targets:
        raise ValueError(
            "No eligible targets. Check scripts/property_scope.json or specify "
            "custom columns with python -m scripts.run --input FILE --properties NAME ..."
        )
    # All targets share the polymer split used later by SISSO. It does
    # not determine the per-property TabPFN folds above.
    split = polymer_split(table, properties)
    # Check each target before fitting any folds. Missingness varies by property.
    for target in targets:
        values = table[target]
        training = values[split == "train"].dropna()
        if len(training) < 2:
            raise ValueError(f"{target} needs at least two training measurements.")
        scale = training.std(ddof=1)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{target} needs a finite, nonzero training standard deviation.")
        for partition in ("validation", "test"):
            if not values[split == partition].notna().any():
                raise ValueError(f"{target} has no measurements in the {partition} set.")
    return table, bits, split, targets, valid


def predict_properties(table, bits, split, targets, device):
    """Predict every target from the original measurements, never previous fills."""
    # Also disable telemetry for runs outside the supplied Conda environment.
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    from tabpfn import TabPFNRegressor

    for target, auxiliary in targets.items():
        print(f"Cross-fitting {target}", flush=True)
        model = TabPFNRegressor(
            model_path=str(CHECKPOINT),
            device=device,
            ignore_pretraining_limits=True,
            random_state=0,
        )
        predictions, fold_ids = cross_fit(table, bits, target, auxiliary, model)
        del model
        measurements = table[target].to_numpy(float)
        features = risk_inputs(
            target, measurements, predictions, fold_ids, bits, split, device
        )
        yield target, features, performance(target, measurements, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, default=ROOT / "data/properties.csv")
    args = parser.parse_args()
    if not Path(args.input).is_file():
        parser.error(
            "Supply a property CSV with --input."
        )
    verify_checkpoint()
    device = default_device()
    print(f"TabPFN device: {device}", flush=True)
    table, bits, split, targets, _ = prepare_input(pd.read_csv(args.input))
    if OOF_METRICS.exists():
        parser.error(f"Existing local run at {OOF_METRICS.parent}")
    WORK.mkdir(parents=True, exist_ok=True)
    run = WORK / "imputation"
    run.mkdir(exist_ok=False)  # Do not mix runs or overwrite previous results.
    np.save(run / "maccs.npy", bits)
    rows = []
    for target, features, metrics in predict_properties(
        table, bits, split, targets, device
    ):
        rows.append(metrics)
        features.to_parquet(run / f"{target}.parquet", index=False)
    # Downstream stages use this file as the list of completed targets.
    OOF_METRICS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OOF_METRICS, index=False, mode="x")


if __name__ == "__main__":
    main()
