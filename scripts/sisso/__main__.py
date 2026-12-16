"""Stage 2. Search for a risk formula or refit the coefficients of the PSI formula."""

import argparse
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from ..config import LOCAL_FORMULA, PSI_FORMULA
from ..risk_features import observations
from .refit_coefficients import repeated_coefficient_refits


def candidate_formulas(shortlist):
    """One row per validated fit, in the same format as the paper's table."""
    return pd.DataFrame(
        [
            {
                "id": model["id"],
                "family": model["family"],
                "terms": model["terms"],
                "complexity": model["complexity"],
                "equation": model["equation"],
                "train_mse": model["train"]["mse"],
                "train_retention": model["train"]["coverage_error"],
                "validation_retention": model["validation"]["coverage_error"],
                "validation_spearman": model["validation"]["rho"],
                "worst_relative_excess": model["validation"]["worst_relative_excess"],
            }
            for model in shortlist
        ]
    )


def coefficient_table(model, train):
    """Keep the coefficients in formula order and label each column by its term."""
    checks = pd.DataFrame(repeated_coefficient_refits(model, train))
    if model["expressions"] == ["D", "(D)**0.5", "((e)**0.5*(s)**0.5)"]:
        terms = ["linear_D", "sqrt_D", "sqrt_e_s"]
    else:
        terms = [f"coef_{expression}" for expression in model["expressions"]]
    # Some positive sums have no intercept. Save a zero for those fits.
    coefficient_rows = checks["refit_coefficients"].tolist()
    if len(coefficient_rows[0]) == len(terms):
        coefficient_rows = [[0.0, *row] for row in coefficient_rows]
    coefficients = pd.DataFrame(coefficient_rows, columns=["intercept", *terms])
    metrics = [
        "seed",
        "n_fit",
        "n_hold",
        "rho",
        "mse",
        "coverage_error",
        "relative_mean_improvement",
    ]
    return pd.concat([checks[metrics], coefficients], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit-coefficients",
        action="store_true",
        help="Refit the paper's three terms on five training subsets without a new search.",
    )
    args = parser.parse_args()
    observed = observations()
    train = observed.loc[observed.split == "train"]
    output = LOCAL_FORMULA.parent
    output.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=8):
        if args.refit_coefficients:
            # Keep this check separate from the refits of a locally selected formula.
            path = output / "psi_coefficient_refits.csv"
            if path.exists():
                parser.error(f"Existing coefficient table at {path}")
            model = json.loads(PSI_FORMULA.read_text(encoding="utf-8"))
            coefficient_table(model, train).to_csv(path, index=False, mode="x")
            return

        from .search import search

        paths = [
            output / name
            for name in (
                "candidate_formulas.csv",
                "coefficient_refits.csv",
                "search_counts.json",
                "candidate_details.json",
                "selected_formula.json",
            )
        ]
        if any(path.exists() for path in paths):
            parser.error(f"Existing local search results in {output}")

        validation = observed.loc[observed.split == "validation"]
        selected, shortlist, counts = search(train, validation)
        refits = coefficient_table(selected, train)
        candidate_formulas(shortlist).to_csv(
            output / "candidate_formulas.csv", index=False, mode="x"
        )
        refits.to_csv(output / "coefficient_refits.csv", index=False, mode="x")

        # The CSV is for inspection. Scoring reads full-precision coefficients,
        # never the rounded expression printed in the table.
        formula = {
            key: selected[key]
            for key in ("id", "expressions", "coefficients", "intercept", "certificate")
        }
        for filename, content in [
            ("search_counts.json", counts),
            ("candidate_details.json", shortlist),
            ("selected_formula.json", formula),
        ]:
            with (output / filename).open("x", encoding="utf-8") as stream:
                json.dump(content, stream, indent=2, allow_nan=False)
        print(selected["equation"])


if __name__ == "__main__":
    main()
