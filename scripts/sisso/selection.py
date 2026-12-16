"""Rank cells by risk, then compare their retained mean absolute errors."""

import numpy as np
from scipy.stats import spearmanr

from ..config import COVERAGE


def retained_counts(sample_count):
    """Match the paper's rounding at 10%, 20%, ..., 100% coverage."""
    return np.array(
        [max(1, round(sample_count * percent / 100)) for percent in COVERAGE]
    )


def curve(error, risk):
    """Average the errors of the lowest-risk cells at each coverage level.

    The caller chooses the population. Search pools all measured properties.
    Validation computes retention separately within each property.
    """
    if len(error) == 0 or len(error) != len(risk):
        raise ValueError("Provide one risk estimate per measured cell")
    order = np.argsort(risk, kind="stable")
    cumulative_error = np.cumsum(np.asarray(error)[order])
    counts = retained_counts(len(error))
    return cumulative_error[counts - 1] / counts


def metrics(error, risk, variance_curve):
    """Compare risk to observed error and to ranking by prediction variance."""
    retained = curve(error, risk)
    # At 100% every ranking retains the same cells. Compare the other nine
    # cutoffs for the worst-case diagnostic, but use all ten for the mean.
    if (variance_curve <= 0).any():
        raise ValueError(
            "Relative retention requires positive errors when ranking by variance"
        )
    relative_excess = retained[:-1] / variance_curve[:-1] - 1
    return {
        "rho": float(spearmanr(error, risk).statistic)
        if np.ptp(risk) and np.ptp(error)
        else None,
        "mse": float(np.mean((risk - error) ** 2)),
        "curve": retained.tolist(),
        "coverage_error": float(retained.mean()),
        "worst_relative_excess": float(relative_excess.max()),
        "relative_mean_improvement": float(1 - retained.mean() / variance_curve.mean()),
        "risk_min": float(risk.min()),
        "risk_max": float(risk.max()),
    }


def signature(candidate):
    """Keep distinct coefficient fits for the same set of symbolic terms."""
    return tuple(candidate["ids"]), tuple(
        round(float(value), 12) for value in candidate["coef"]
    )


def diverse_shortlist(candidates, n=12):
    """Pick up to n new fits per training objective and term count.

    A formula that excels at estimating error magnitude (MSE) may rank cells
    poorly. The two retention objectives also reward useful orderings.
    """
    selected, seen = [], set()
    for term_count in (1, 2, 3):
        # ID zero represents the intercept and does not count as a term.
        group = [
            candidate
            for candidate in candidates
            if len(set(candidate["ids"]) - {0}) == term_count
        ]
        for objective in ("mse", "mean", "worst"):
            added = 0
            for candidate in sorted(group, key=lambda row: row[objective]):
                key = signature(candidate)
                if key in seen:
                    continue
                seen.add(key)
                selected.append(candidate)
                added += 1
                if added >= n:
                    break
    return selected
