"""Nonnegative risk with signed coefficients via weighted AM–GM.

In the PSI formula the intercept and linear distance term bound the negative
root term since b0 + b1*D >= 2*sqrt(b0*b1)*sqrt(D). Thus b0,b1 >= 0 and
b2 >= -2*sqrt(b0*b1) allow b2*sqrt(D) to be negative while the sum
stays nonnegative. The remaining sqrt(e*s) term has positive weight.
"""

import itertools
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize


class FitStatistics(NamedTuple):
    """Shared moments of the scaled design X and the observed error a.

    gram = X.T @ X / n and cross = X.T @ a / n. A candidate with only
    three terms needs a small submatrix even when there are many cells.
    """

    gram: np.ndarray
    cross: np.ndarray
    mean_square_error_target: float
    scales: np.ndarray
    mean_error_target: float


def circuit_specs(items):
    """Find potentially negative terms covered by positive monomials.

    A weighted average of exponent vectors describes the weighted geometric
    mean of the corresponding monomials. We allow up to three nonconstant
    terms. A spare slot can hold an independently nonnegative descriptor.
    """
    # Prepend the constant (all powers zero) to match design column IDs.
    powers = [(0.0,) * 5] + [item["powers"] for item in items]
    monomials = [
        index for index, exponents in enumerate(powers) if exponents is not None
    ]
    # The last input, zpred, can be negative. Only even powers can supply
    # a nonnegative term on the left of the AM–GM inequality.
    nonnegative = [index for index in monomials if powers[index][-1] in (0, 2)]
    specifications = {}
    for target in monomials[1:]:
        pool = [index for index in nonnegative if index != target]
        # Appending a 1 enforces that the weights sum to one.
        target_powers = np.r_[powers[target], 1.0]
        for count in (2, 3):
            for positive in itertools.combinations(pool, count):
                support = set(positive) | {target}
                if len(support - {0}) > 3:
                    continue
                basis = np.array([np.r_[powers[index], 1.0] for index in positive]).T
                if np.linalg.matrix_rank(basis) < count:
                    continue
                weights = np.linalg.lstsq(basis, target_powers, rcond=None)[0]
                if (
                    np.max(np.abs(basis @ weights - target_powers)) > 1e-10
                    or weights.min() <= 1e-9
                ):
                    continue

                extras = [None]
                if len(support - {0}) < 3:
                    extras.extend(
                        index
                        for index, item in enumerate(items, start=1)
                        if item["nonnegative"] and index not in support
                    )
                for extra in extras:
                    ids = sorted(
                        support | {0} | ({extra} if extra is not None else set())
                    )
                    specifications[(tuple(ids), positive, target)] = {
                        "ids": ids,
                        "positive": list(positive),
                        "negative": target,
                        "lambda": weights.tolist(),
                        "signed_z": bool(powers[target][-1] == 1),
                        "extra": extra,
                    }
    return list(specifications.values())


def fit_circuit(spec, stats: FitStatistics):
    """Fit one signed expression by constrained least squares in scaled units."""
    ids = spec["ids"]
    gram = stats.gram[np.ix_(ids, ids)]
    cross = stats.cross[ids]
    # The certificate refers to global column IDs. The optimizer sees only
    # the coefficients for this candidate, in the order given by ids.
    positive = np.array([ids.index(index) for index in spec["positive"]])
    signed = ids.index(spec["negative"])
    weights = np.array(spec["lambda"])
    # AM–GM applies to coefficients before descriptor scaling. Convert the bound
    # to the units of the RMS-scaled design used by the optimizer.
    scale_factor = stats.scales[spec["negative"]] * np.prod(
        (1 / (weights * stats.scales[spec["positive"]])) ** weights
    )
    both_signs = spec["signed_z"]
    bounds = [(1e-12, None)] * len(ids)
    bounds[signed] = (None, None) if both_signs else (None, 0.0)
    initial = np.full(len(ids), max(stats.mean_error_target, 1e-4) / len(ids))
    initial[signed] = 0.0

    def allowed_magnitude(coefficients):
        positive_values = np.maximum(coefficients[positive], 1e-30)
        return float(scale_factor * np.prod(positive_values**weights))

    def loss(coefficients):
        return float(
            coefficients @ gram @ coefficients
            - 2 * cross @ coefficients
            + stats.mean_square_error_target
        )

    def gradient(coefficients):
        return 2 * (gram @ coefficients - cross)

    def slack(coefficients):
        # SLSQP requires all returned values to be >= 0. An odd power of
        # zpred can change sign, so both coefficient directions need a bound.
        limit = allowed_magnitude(coefficients)
        value = coefficients[signed]
        if both_signs:
            return np.array([limit - value, limit + value])
        return np.array([limit + value])

    def slack_jacobian(coefficients):
        derivative = np.zeros(len(ids))
        derivative[positive] = (
            allowed_magnitude(coefficients)
            * weights
            / np.maximum(coefficients[positive], 1e-30)
        )
        derivative[signed] = 1
        if both_signs:
            opposite = derivative.copy()
            opposite[signed] = -1
            return np.array([opposite, derivative])
        return derivative[None, :]

    solution = minimize(
        loss,
        initial,
        jac=gradient,
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": slack, "jac": slack_jacobian}],
        method="SLSQP",
        options={"ftol": 1e-11, "maxiter": 400},
    )
    if not solution.success:
        return {"failure": str(solution.message), "spec": spec}
    coefficients = solution.x.copy()
    if not np.isfinite(coefficients).all() or slack(coefficients).min() < -1e-6:
        return {"failure": str(solution.message), "spec": spec}
    if np.any(np.delete(coefficients, signed) < 0):
        return {"failure": "Negative coefficient on a required positive term"}

    # Leave a small numerical margin at the certificate boundary. This
    # changes only the fitted coefficient. Individual risks are never clipped.
    limit = allowed_magnitude(coefficients) * (1 - 1e-9)
    if abs(coefficients[signed]) >= limit:
        coefficients[signed] = np.sign(coefficients[signed]) * limit
    return {
        "ids": ids,
        "coef": coefficients.tolist(),
        "mse": loss(coefficients),
        "family": "signed_AMGM_certificate",
        "certificate": spec,
        "solver_success": bool(solution.success),
        "solver_message": str(solution.message),
        "constraint_slack": float(slack(coefficients).min()),
    }
