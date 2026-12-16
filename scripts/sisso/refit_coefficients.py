"""Check whether the chosen equation is stable under a change of fit polymers.

Keep the formula structure, TabPFN predictions and neighbour sets fixed.
Re-estimate property scales and coefficients on 80% of the training polymers
and evaluate on the other 20%. No outer validation or test cells enter here.
"""

import numpy as np
from scipy.optimize import nnls

from ..config import INNER_SEEDS
from .constraints import FitStatistics, fit_circuit
from .descriptors import evaluate, library, scaled_design
from .selection import curve, metrics


def inner_training_statistics(fit):
    """Estimate per-property scales on the inner fit polymers only."""
    stats = fit.groupby("property").agg(
        target_sd=("y_true", "std"), target_mean=("y_true", "mean")
    )
    if not np.isfinite(stats.target_sd).all() or (stats.target_sd <= 0).any():
        raise ValueError(
            "Each property needs a positive inner training standard deviation"
        )
    squared_error = (fit.y_true - fit.y_pred) ** 2
    rmse = np.sqrt(squared_error.groupby(fit.property).mean())
    stats["e"] = rmse / stats.target_sd
    return stats


def normalize_inner_split(frame, stats):
    """Use the same inner training statistics for fit and held-out polymers."""
    inner_sd = frame.property.map(stats.target_sd)
    if inner_sd.isna().any():
        raise ValueError("A property has no inner-fit samples")
    inner_mean = frame.property.map(stats.target_mean)

    # Recover the prediction spread and neighbour gap in the property's units.
    # For example, s = 0.20 on a 50 K scale represents a spread of 10 K.
    # On an inner training scale of 40 K the same spread gives s = 0.25.
    # D is dimensionless and f remains available for alternative formulas.
    prediction_sd = frame["s"] * frame["sd_train"]
    neighbor_gap = frame["f"] * frame["sd_train"]
    return frame.assign(
        sd_train=inner_sd,
        s=prediction_sd / inner_sd,
        f=neighbor_gap / inner_sd,
        e=frame.property.map(stats.e),
        a=(frame.y_true - frame.y_pred).abs() / inner_sd,
        zpred=(frame.y_pred - inner_mean) / inner_sd,
    )


def refit(model, fit, hold):
    """Refit the chosen terms only. Held-out errors are used for evaluation."""
    statistics = inner_training_statistics(fit)
    fit = normalize_inner_split(fit, statistics)
    hold = normalize_inner_split(hold, statistics)
    items = library()
    design, scales = scaled_design(evaluate(items, fit))
    held_design, _ = scaled_design(evaluate(items, hold), scales)
    training_error = fit.a.to_numpy()

    # The PSI formula file contains the certificate directly. Locally
    # selected positive sums have only the term IDs in their training fit.
    certificate = model["certificate"]
    if isinstance(certificate, dict):
        ids = certificate["ids"]
        solver_inputs = FitStatistics(
            gram=design.T @ design / len(training_error),
            cross=design.T @ training_error / len(training_error),
            mean_square_error_target=float(np.mean(training_error**2)),
            scales=scales,
            mean_error_target=float(training_error.mean()),
        )
        result = fit_circuit(certificate, solver_inputs)
        if "failure" in result or not result["solver_success"]:
            raise RuntimeError(result.get("failure") or result.get("solver_message"))
        coefficients = np.array(result["coef"])
    else:
        ids = model["internal_fit"]["ids"]
        coefficients, _ = nnls(design[:, ids], training_error, maxiter=300)

    held_risk = held_design[:, ids] @ coefficients
    if not np.isfinite(held_risk).all() or held_risk.min() < -1e-8:
        raise ValueError("The refitted expression produced invalid held-out risks")
    held_error = hold.a.to_numpy()
    variance_curve = curve(held_error, hold.s.to_numpy() ** 2)
    return {
        **metrics(held_error, held_risk, variance_curve),
        "refit_coefficients": (coefficients / scales[ids]).tolist(),
        "n_fit": len(fit),
        "n_hold": len(hold),
    }


def repeated_coefficient_refits(model, train):
    """Split unique polymers so every property of a polymer stays on one side."""
    if "split" in train and not train.split.eq("train").all():
        raise ValueError("Coefficient refits accept secondary training cells only")
    polymer_ids = train.polymer_id.unique()
    fit_count = round(0.8 * len(polymer_ids))
    rows = []
    for seed in INNER_SEEDS:
        fit_ids = np.random.default_rng(seed).permutation(polymer_ids)[:fit_count]
        in_fit = train.polymer_id.isin(fit_ids)
        diagnostics = refit(model, train[in_fit], train[~in_fit])
        rows.append({"seed": seed, **diagnostics})
    return rows
