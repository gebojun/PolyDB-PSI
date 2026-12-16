"""Fit candidate risks on training polymers, then select one on validation.

A candidate stores column IDs and coefficients in a scaled linear system.
Only the shortlisted formulas are converted back to the paper's input units.
The test partition never enters this module.
"""

import itertools

import numpy as np
import torch

from ..config import default_device
from .constraints import FitStatistics, circuit_specs, fit_circuit
from .descriptors import evaluate, library, scaled_design
from .selection import curve, diverse_shortlist, metrics, retained_counts, signature


def search(train, validation):
    """Return the selected expression, all shortlisted models and search counts."""
    if train.empty or validation.empty:
        raise ValueError("Both training and validation observations are required")
    if set(train.polymer_id).intersection(validation.polymer_id):
        raise ValueError("Training and validation polymers overlap")

    device = default_device()
    items = library()
    descriptors = evaluate(items, train)
    design, scales = scaled_design(descriptors)
    error = train.a.to_numpy(float)
    variance_curve = curve(error, train.s.to_numpy() ** 2)
    if np.any(variance_curve <= 0):
        raise ValueError(
            "Relative retention requires non-zero errors when ranking by variance."
        )

    # Compute these moments once. All candidate fits reuse the same observations.
    inputs = torch.tensor(design, device=device, dtype=torch.float64)
    response = torch.tensor(error, device=device, dtype=torch.float64)
    gram = inputs.T @ inputs / len(error)
    cross = inputs.T @ response / len(error)
    stats = FitStatistics(
        gram=gram.cpu().numpy(),
        cross=cross.cpu().numpy(),
        mean_square_error_target=float(np.mean(error**2)),
        scales=scales,
        mean_error_target=float(error.mean()),
    )

    # Two ways to guarantee nonnegative risk: sums of nonnegative terms
    # and signed expressions certified by the weighted AM–GM inequality.
    candidates, tested = positive_sums(
        items, gram, cross, stats.mean_square_error_target
    )
    specifications = circuit_specs(items)
    failures = 0
    for specification in specifications:
        candidate = fit_circuit(specification, stats)
        if "failure" in candidate:
            failures += 1
        else:
            candidates.append(candidate)

    control = variance_control(items, stats)
    candidates.append(control)
    unique = {}
    for candidate in candidates:
        unique.setdefault(signature(candidate), candidate)
    candidates = list(unique.values())

    # Use only training data to fit coefficients and shortlist candidates.
    shortlist = screen(candidates, control, inputs, response, variance_curve)
    models = validate(
        shortlist, items, scales, descriptors, error, variance_curve, validation
    )
    selected = min(
        models,
        key=lambda model: (model["validation"]["coverage_error"], model["complexity"]),
    )
    counts = {
        "continuous_OLS_fits": tested,
        "constrained_structures": len(specifications),
        "constrained_failures": failures,
        "certified_candidates": len(candidates),
        "shortlist_n": len(models),
    }
    return selected, models, counts


def variance_control(items, stats):
    """Fit a single multiplier on s² for comparing error magnitudes.

    The multiplier does not affect the order in the variance ranking.
    """
    index = next(
        index for index, item in enumerate(items, start=1) if item["expr"] == "(s)**2"
    )
    second_moment = stats.gram[index, index]
    if second_moment <= 0:
        raise ValueError("No prediction variance in training data")
    return {
        "ids": [index],
        "coef": [float(stats.cross[index] / second_moment)],
        "mse": float(
            stats.mean_square_error_target - stats.cross[index] ** 2 / second_moment
        ),
        "family": "variance_control",
        "certificate": "positive variance",
    }


def positive_sums(items, gram, cross, target_second_moment):
    """Enumerate one to three terms, trying each set with and without an intercept."""
    candidates = []
    tested = 0
    nonnegative = np.r_[True, [item["nonnegative"] for item in items]]
    for term_count in (1, 2, 3):
        supports = list(itertools.combinations(range(1, len(items) + 1), term_count))
        for with_intercept in (False, True):
            all_ids = np.array(
                [((0,) + terms) if with_intercept else terms for terms in supports], int
            )
            # Batch small independent least-squares systems to bound device memory.
            for begin in range(0, len(all_ids), 2048):
                ids = all_ids[begin : begin + 2048]
                columns = torch.tensor(ids, device=gram.device)
                sub_gram = gram[columns[:, :, None], columns[:, None, :]]
                sub_cross = cross[columns]
                # Skip singular and nearly collinear descriptor combinations.
                eigenvalues = torch.linalg.eigvalsh(sub_gram)
                full_rank = eigenvalues[:, 0] > 1e-10 * eigenvalues[:, -1]
                if not full_rank.any():
                    continue
                ids = ids[full_rank.cpu().numpy()]
                sub_gram = sub_gram[full_rank]
                sub_cross = sub_cross[full_rank]
                coefficients = torch.linalg.solve(
                    sub_gram, sub_cross.unsqueeze(-1)
                ).squeeze(-1)
                loss = (
                    target_second_moment
                    - 2 * (coefficients * sub_cross).sum(1)
                    + torch.einsum("bi,bij,bj->b", coefficients, sub_gram, coefficients)
                )
                weights = coefficients.cpu().numpy()
                errors = loss.cpu().numpy()
                tested += len(ids)
                # A nonnegative weight alone is insufficient if its term can change sign.
                feasible = (weights >= 0).all(1) & nonnegative[ids].all(1)
                for index in np.flatnonzero(feasible):
                    candidates.append(
                        {
                            "ids": ids[index].tolist(),
                            "coef": weights[index].tolist(),
                            "mse": float(errors[index]),
                            "family": "positive_sum",
                            "certificate": "nonnegative weighted sum",
                        }
                    )
    return candidates, tested


def screen(candidates, control, inputs, response, variance_curve):
    """Score training retention for many formulas without storing all predictions."""
    device = inputs.device
    counts = torch.tensor(retained_counts(len(response)), device=device)
    variance_reference = torch.tensor(variance_curve, device=device)
    for begin in range(0, len(candidates), 128):
        batch = candidates[begin : begin + 128]
        # Four slots accommodate the intercept and up to three terms.
        # A coefficient of zero makes each unused slot contribute nothing.
        ids = np.zeros((len(batch), 4), int)
        weights = np.zeros((len(batch), 4))
        for index, candidate in enumerate(batch):
            width = len(candidate["ids"])
            ids[index, :width] = candidate["ids"]
            weights[index, :width] = candidate["coef"]
        columns = torch.tensor(ids, device=device)
        coefficients = torch.tensor(weights, device=device)
        # Rows index formulas and columns index measured cells.
        risks = sum(
            inputs[:, columns[:, slot]].T * coefficients[:, slot, None]
            for slot in range(4)
        )
        if not torch.isfinite(risks).all() or float(risks.min()) < -1e-8:
            raise ValueError("A candidate violated the nonnegative risk constraint")
        order = torch.argsort(risks, dim=1, stable=True)
        retained = torch.cumsum(response[order], 1)[:, counts - 1] / counts[None, :]
        means = retained.mean(1).cpu().numpy()
        worst = (
            (retained[:, :-1] / variance_reference[None, :-1] - 1)
            .max(1)
            .values.cpu()
            .numpy()
        )
        for candidate, mean, excess in zip(batch, means, worst, strict=True):
            candidate.update(mean=float(mean), worst=float(excess))
    shortlist = diverse_shortlist(candidates)
    shortlist.append(control)
    return shortlist


def validate(
    shortlist,
    items,
    scales,
    train_descriptors,
    train_error,
    train_variance_curve,
    validation,
):
    """Evaluate the shortlisted fits on validation data using training scales."""
    validation_descriptors = evaluate(items, validation)
    validation_error = validation.a.to_numpy(float)
    validation_variance_curve = curve(validation_error, validation.s.to_numpy() ** 2)
    models = []
    for index, candidate in enumerate(shortlist):
        ids = np.asarray(candidate["ids"])
        # Undo RMS scaling. The intercept is column zero of the design,
        # whereas the descriptor matrix starts directly with the first term.
        weights = np.asarray(candidate["coef"]) / scales[ids]
        intercept = float(weights[ids == 0].sum())
        columns = ids[ids > 0] - 1
        coefficients = weights[ids > 0]
        terms = [items[column] for column in columns]
        expressions = [term["expr"] for term in terms]
        train_risk = train_descriptors[:, columns] @ coefficients + intercept
        validation_risk = validation_descriptors[:, columns] @ coefficients + intercept
        if min(train_risk.min(), validation_risk.min()) < -1e-8:
            raise ValueError(f"Negative risk for candidate {index}")

        # Count operations, coefficient multiplications, additions and the intercept.
        complexity = (
            sum(term["ops"] + 1 for term in terms)
            + max(0, len(terms) - 1)
            + (intercept != 0)
        )
        equation = " + ".join(
            [f"{intercept:.12g}"]
            + [
                f"{value:.12g}*({expression})"
                for value, expression in zip(coefficients, expressions, strict=True)
            ]
        ).replace("+ -", "- ")
        models.append(
            {
                "id": index,
                "kind": "certified_SISSO_extension",
                "family": candidate["family"],
                "terms": len(terms),
                "expressions": expressions,
                "coefficients": coefficients.tolist(),
                "intercept": intercept,
                "equation": equation,
                "complexity": complexity,
                "certificate": candidate["certificate"],
                "internal_fit": candidate,
                "train": metrics(train_error, train_risk, train_variance_curve),
                "validation": metrics(
                    validation_error, validation_risk, validation_variance_curve
                ),
            }
        )
    return models
