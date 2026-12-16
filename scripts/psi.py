"""Stage 3. Calculate PSI and assign support levels to each property estimate."""

import argparse
import json

import numpy as np
import pandas as pd

from .config import (
    HIGH,
    LOCAL_FORMULA,
    LOCAL_RESULTS,
    MID,
    OOF_METRICS,
    PSI_FORMULA,
    SCOPE,
    WORK,
)
from .risk_features import feature_tables


def estimate_risk(e, s, D):
    """Estimate normalized absolute error using the formula in the paper.

    e is the property's normalized training OOF error, s is the normalized
    spread of this cell's predictions, and D is mean 5NN distance.
    """
    model = json.loads(PSI_FORMULA.read_text(encoding="utf-8"))
    e, s, D = np.broadcast_arrays(e, s, D)
    if not (
        np.isfinite([e, s, D]).all()
        and (e >= 0).all()
        and (s >= 0).all()
        and ((D >= 0) & (D <= 1)).all()
    ):
        raise ValueError("Require e,s >= 0 and D in [0,1]")
    # Keep full precision here. Near its minimum the distance contribution
    # is sensitive to rounding the three coefficients printed in the paper.
    linear_weight, root_weight, interaction_weight = model["coefficients"]
    distance_risk = model["intercept"] + linear_weight * D + root_weight * np.sqrt(D)
    spread_risk = interaction_weight * np.sqrt(e * s)
    return distance_risk + spread_risk


def local_risk(frame, model):
    """Evaluate the terms and coefficients selected by a local search."""
    from .sisso.descriptors import evaluate, library

    by_expression = {item["expr"]: item for item in library()}
    terms = [by_expression[name] for name in model["expressions"]]
    return model["intercept"] + evaluate(terms, frame) @ model["coefficients"]


def psi(risk):
    """Map lower estimated absolute error to higher support, in (0, 1]."""
    risk = np.asarray(risk, dtype=float)
    if not np.isfinite(risk).all() or (risk < 0).any():
        raise ValueError("Risk must be finite and nonnegative")
    return 1 / (1 + risk)


def tiers(score):
    """Include each boundary in the higher tier: 0.60 is mid, 0.75 is high."""
    return np.select([score >= HIGH, score >= MID], ["high", "mid"], default="low")


def coverage_counts(scored):
    """Measured cells provide context. Only missing cells count toward PSI tiers."""
    target = scored.property.iloc[0]
    missing = scored.split == "missing"
    counts = scored.loc[missing, "tier"].value_counts()
    return {
        "property": target,
        "category": SCOPE["targets"][target],
        "observed_n": int((~missing).sum()),
        **{tier: int(counts.get(tier, 0)) for tier in ("high", "mid", "low")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--use-local-formula",
        action="store_true",
        help="Score with the formula selected by the local SISSO run",
    )
    args = parser.parse_args()
    if not OOF_METRICS.is_file():
        parser.error("Run python -m scripts.impute first.")
    if args.use_local_formula and not LOCAL_FORMULA.is_file():
        parser.error("Run python -m scripts.sisso before using --use-local-formula.")
    model = (
        json.loads(LOCAL_FORMULA.read_text(encoding="utf-8"))
        if args.use_local_formula
        else None
    )
    # Keep scores from a local search separate from those calculated with the paper's formula.
    out = WORK / ("local_formula_scores" if args.use_local_formula else "psi_scores")
    summary = (
        LOCAL_RESULTS
        / "psi"
        / (
            "local_formula_tier_counts.csv"
            if args.use_local_formula
            else "support_tier_counts.csv"
        )
    )
    if summary.exists():
        parser.error(f"Local counts already exist at {summary}")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for table in feature_tables():
        if model is None:
            risk = estimate_risk(table.e, table.s, table.D)
        else:
            risk = local_risk(table, model)
        table["psi"] = psi(risk)
        table["tier"] = tiers(table.psi)
        rows.append(coverage_counts(table))

        # Per-cell outputs stay under work/. Only the aggregate table is
        # relevant to the published coverage statistics.
        target = table.property.iloc[0]
        columns = ["polymer_id", "property", "split", "y_pred", "psi", "tier"]
        table[columns].to_parquet(out / f"{target}.parquet", index=False)
    summary.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(summary, index=False, mode="x")


if __name__ == "__main__":
    main()
