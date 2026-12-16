"""Fill a polymer CSV with TabPFN and score gaps with a fitted or published PSI formula."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import time_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import PSI_FORMULA, WORK, default_device
from .impute import predict_properties, prepare_input, verify_checkpoint
from .psi import local_risk, psi, tiers
from .sisso.selection import curve


def read_table(path):
    """Preserve original text, including identifiers, units and measured precision."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or not all(header) or len(header) != len(set(header)):
        raise ValueError("Provide a CSV with unique, nonempty column names.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def fit_formula(observed):
    """Learn one risk function across properties from measured cells only."""
    from .sisso.search import search

    with threadpool_limits(limits=8):
        selected, _, _ = search(
            observed.loc[observed.split == "train"],
            observed.loc[observed.split == "validation"],
        )
    return {
        key: selected[key]
        for key in (
            "id",
            "equation",
            "expressions",
            "intercept",
            "coefficients",
            "certificate",
        )
    }


def test_errors(observed, formula):
    """Check the selected ranking on measured test cells in the property's units."""
    rows = []
    test = observed.loc[observed.split == "test"]
    for target, group in test.groupby("property", sort=False):
        error = (group.y_pred - group.y_true).abs().to_numpy()
        retained = curve(error, local_risk(group, formula))
        rows.append(
            {
                "property": target,
                "test_n": len(group),
                "test_mae": retained[-1],
                "test_mae_top_10pct_psi": retained[0],
            }
        )
    return pd.DataFrame(rows)


def run(path, properties, *, published_formula=False):
    original = read_table(path)
    table, bits, split, targets, valid = prepare_input(
        original.replace(r"^\s*$", np.nan, regex=True), properties
    )
    if not valid.all():
        print(f"Leaving {(~valid).sum()} unparseable structures unchanged.")
    if not table[list(targets)].isna().any().any():
        raise ValueError(
            "No blank cells in the selected properties on valid structures."
        )

    verify_checkpoint()
    device = default_device()
    output = WORK / "runs" / str(time_ns())
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {output}", flush=True)
    print(f"TabPFN device: {device}", flush=True)
    completed = original.copy()
    measurements, gaps, metrics = [], [], []
    for target, features, summary in predict_properties(
        table, bits, split, targets, device
    ):
        # Map filtered fingerprint indices back to the original CSV before filling.
        indices = np.flatnonzero(valid)[features.polymer_id.to_numpy()]
        features["smiles"] = original.smiles.to_numpy()[indices]
        missing = features.split.eq("missing").to_numpy()
        completed.loc[indices[missing], target] = (
            features.loc[missing, "y_pred"].astype(str).to_numpy()
        )
        measurements.append(features.loc[~missing])
        gaps.append(features.loc[missing])
        metrics.append(summary)

    completed.to_csv(output / "completed.csv", index=False)
    observed = pd.concat(measurements, ignore_index=True)
    imputed = pd.concat(gaps, ignore_index=True)
    observed.to_csv(output / "oof_predictions.csv", index=False)
    if published_formula:
        print("Using the published PolyDB risk formula.", flush=True)
        formula = json.loads(PSI_FORMULA.read_text(encoding="utf-8"))
        formula["source"] = "PolyDB"
    else:
        print("Fitting the risk formula from out-of-fold errors.", flush=True)
        formula = fit_formula(observed)
        print(f"R = {formula['equation']}", flush=True)
    (output / "selected_formula.json").write_text(
        json.dumps(formula, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Use the selected coefficients at full precision for every gap.
    imputed["risk"] = local_risk(imputed, formula)
    imputed["psi"] = psi(imputed.risk)
    imputed["tier"] = tiers(imputed.psi)
    columns = [
        "smiles",
        "property",
        "y_pred",
        "psi",
        "tier",
        "risk",
        "e",
        "s",
        "D",
        "f",
        "zpred",
    ]
    imputed[columns].to_csv(output / "imputed_psi.csv", index=False)
    summary = pd.DataFrame(metrics).merge(
        test_errors(observed, formula), on="property", how="left"
    )
    summary.to_csv(output / "metrics.csv", index=False)
    print(f"Filled and scored {len(imputed)} cells. See {output / 'imputed_psi.csv'}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV with smiles and numeric properties",
    )
    parser.add_argument(
        "--properties",
        nargs="+",
        metavar="NAME",
        help="Treat these columns as one related group. Defaults to the PolyDB property groups.",
    )
    parser.add_argument(
        "--published-formula",
        action="store_true",
        help="Use the published PolyDB coefficients and skip the formula search.",
    )
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    try:
        run(args.input, args.properties, published_formula=args.published_formula)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
