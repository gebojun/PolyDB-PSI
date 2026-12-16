"""Evaluate PSI on the internal test set of out-of-fold predictions."""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

from .config import COVERAGE, LOCAL_RESULTS, WORK
from .psi import estimate_risk, psi
from .risk_features import observations
from .sisso.selection import curve


def distance_variance(validation):
    """Fit v(D) = slope * D + intercept by Gaussian negative log likelihood."""
    distance = validation.D.to_numpy()
    error = validation.a.to_numpy()

    def negative_log_likelihood(parameters):
        slope, intercept = parameters
        variance = slope * distance + intercept
        if (variance <= 0).any():
            return np.inf
        # Squared normalized absolute errors equal squared signed residuals.
        return 0.5 * np.sum(np.log(2 * np.pi) + np.log(variance) + error**2 / variance)

    fit = minimize(negative_log_likelihood, (0.1, 0.1), method="Nelder-Mead")
    slope, intercept = fit.x
    # A linear variance stays positive on [0, 1] if both endpoints are positive.
    if fit.success and min(intercept, slope + intercept) > 0:
        return slope, intercept

    # If the direct fit fails, optimize log v(0) and log v(1) to enforce positivity.
    def endpoint_loss(log_endpoints):
        left, right = np.exp(log_endpoints)
        return negative_log_likelihood((right - left, left))

    initial = np.repeat(np.log(max(np.mean(error**2), 1e-6)), 2)
    fit = minimize(
        endpoint_loss,
        initial,
        method="Nelder-Mead",
        bounds=[(-23, 23)] * 2,
        options={"maxiter": 4000},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    left, right = np.exp(fit.x)
    return right - left, left


def rf_error(train, test):
    """Predict normalized absolute error using distance, variance and z-score."""

    def inputs(table):
        return np.column_stack([table.D, table.s**2, table.zpred])

    forest = RandomForestRegressor(
        n_estimators=50, max_depth=10, random_state=20261119, n_jobs=1
    )
    forest.fit(inputs(train), train.a)
    return forest.predict(inputs(test))


def sum_variances(validation, test):
    """Put distance-derived and repeat variances on comparable robust scales."""
    slope, intercept = distance_variance(validation)

    def variances(table):
        return np.column_stack([slope * table.D + intercept, table.s**2])

    # Both component medians and interquartile ranges come from validation.
    scaler = RobustScaler().fit(variances(validation))
    return scaler.transform(variances(test)).sum(axis=1)


def mahalanobis(train, test, bits):
    """Measure distance to the training centre in 167-bit MACCS space."""
    training_bits = bits[train.polymer_id.to_numpy()].astype(float)
    test_bits = bits[test.polymer_id.to_numpy()].astype(float)
    # Shrinkage stabilizes the covariance when many bits are correlated.
    # sklearn returns the squared distance, whereas the paper reports distance.
    metric = LedoitWolf().fit(training_bits)
    squared_distance = metric.mahalanobis(test_bits)
    return np.sqrt(np.maximum(squared_distance, 0))


def comparison_scores(train, validation, test, bits):
    """Return comparison scores in test-cell order, with higher values indicating higher risk."""
    return {
        "Variance": test.s.to_numpy() ** 2,
        "Distance": test.D.to_numpy(),
        "Diff5NN": test.f.to_numpy(),
        "RF Error": rf_error(train, test),
        "Sum Variances": sum_variances(validation, test),
        "Mahalanobis": mahalanobis(train, test, bits),
    }


def risk_metrics_by_split(frame):
    """Compare predicted risk and observed error across all cells in each split."""
    rows = []
    for split in ("train", "validation", "test"):
        cells = frame[frame.split == split]
        risk = estimate_risk(cells.e, cells.s, cells.D)
        rows.append(
            {
                "split": split,
                "properties": cells.property.nunique(),
                "observations": len(cells),
                "pooled_rho": spearmanr(cells.a, risk).statistic,
                "mean_squared_error": np.mean((cells.a.to_numpy() - risk) ** 2),
            }
        )
    return pd.DataFrame(rows)


def retention(error, score):
    """Return the retained error for each coverage level of one property."""
    if score is None:
        # Under uniform sampling, the expected subset mean equals the full mean.
        return np.full(len(COVERAGE), np.mean(error))
    return curve(error, score)


def evaluate(frame, bits):
    """Return all property correlations and the property-equal retention curves."""
    if frame.groupby("polymer_id").split.nunique().max() > 1:
        raise ValueError("Polymer overlap between risk-model partitions")
    correlations, curves = [], []
    for target, cells in frame.groupby("property", sort=True):
        train = cells[cells.split == "train"]
        validation = cells[cells.split == "validation"]
        test = cells[cells.split == "test"]
        if min(len(train), len(validation), len(test)) < 2:
            raise ValueError(f"Insufficient samples for {target}")
        risk = estimate_risk(test.e, test.s, test.D)
        error = test.a.to_numpy()

        # Higher support should correlate with lower absolute error.
        rho, p_value = spearmanr(error, psi(risk))
        correlations.append(
            {
                "property": target,
                "n": len(test),
                "rho_error_psi": rho,
                "minus_rho": -rho,
                "p_uncorrected": p_value,
            }
        )

        # Ranking by increasing risk is equivalent to ranking by decreasing PSI.
        methods = {
            "PSI": risk,
            **comparison_scores(train, validation, test, bits),
            "Random": None,
        }
        for method, score in methods.items():
            retained = retention(error, score)
            curves.extend(
                {
                    "method": method,
                    "coverage": percent,
                    "mean_error": mean_error,
                    "property": target,
                }
                for percent, mean_error in zip(COVERAGE, retained, strict=True)
            )
    # Average the property means. Pooling all cells here would give the
    # most frequently measured properties a disproportionate influence.
    summary = (
        pd.DataFrame(curves)
        .groupby(["method", "coverage"], as_index=False)
        .agg(mean_error=("mean_error", "mean"), properties=("property", "nunique"))
    )
    return pd.DataFrame(correlations), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    out = LOCAL_RESULTS / "psi"
    if any(
        (out / filename).exists()
        for filename in (
            "error_correlations.csv",
            "retention_curves.csv",
            "risk_metrics_by_split.csv",
        )
    ):
        parser.error(f"Existing PSI validation tables at {out}")
    frame = observations()
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        correlations, retention_curves = evaluate(
            frame, np.load(WORK / "imputation/maccs.npy")
        )
    # PSI tier counts are written independently by scripts.psi.
    tables = {
        "error_correlations.csv": correlations,
        "retention_curves.csv": retention_curves,
        "risk_metrics_by_split.csv": risk_metrics_by_split(frame),
    }
    for filename, table in tables.items():
        table.to_csv(out / filename, index=False, mode="x")


if __name__ == "__main__":
    main()
