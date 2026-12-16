"""Symbolic descriptors and their numerical columns share one construction order.

Search IDs are one-based. ID 0 is the intercept, so the expression for
descriptor ID k is items[k-1]. The expression strings are never executed.
"""

import itertools
from math import prod

import numpy as np

FEATURES = ("e", "s", "D", "f", "zpred")
# zpred can be negative. Only nonnegative inputs admit a real square root.
EXPONENTS = {name: (1.0, 0.5, 2.0) for name in FEATURES[:-1]}
EXPONENTS["zpred"] = (1.0, 2.0)


def library():
    """Build 14 single-variable terms, 78 products and 10 additional functions.

    Each monomial stores its exponent vector in FEATURES order. For example,
    sqrt(e)*sqrt(s) has powers (0.5, 0.5, 0, 0, 0). The nonnegativity solver
    uses these powers to find valid combinations of signed coefficients.
    """
    items = []

    def add(expression, powers, depth, operations, proof=None):
        items.append(
            {
                "expr": expression,
                "powers": powers,
                "depth": depth,
                "ops": operations,
                "nonnegative": powers is None or powers[-1] in (0, 2),
                "proof": proof
                or "monomial on nonnegative inputs; zpred even if present",
            }
        )

    variants = []
    for position, name in enumerate(FEATURES):
        group = []
        for exponent in EXPONENTS[name]:
            powers = [0.0] * len(FEATURES)
            powers[position] = exponent
            expression = name if exponent == 1 else f"({name})**{exponent:g}"
            depth = int(exponent != 1)
            add(expression, tuple(powers), depth, depth)
            group.append(items[-1])
        variants.append(group)

    for first, second in itertools.combinations(variants, 2):
        for left, right in itertools.product(first, second):
            add(
                f"({left['expr']}*{right['expr']})",
                tuple(np.add(left["powers"], right["powers"])),
                1 + max(left["depth"], right["depth"]),
                left["ops"] + right["ops"] + 1,
            )

    # These functions have separate domain arguments rather than monomial powers.
    for left, right in itertools.combinations(FEATURES[:-1], 2):
        add(f"sqrt({left}+{right})", None, 2, 2, "square root of nonnegative sum")
    add("sqrt(1+D)", None, 2, 2, "D >= 0")
    add("sqrt(1-D)", None, 2, 2, "0 <= D <= 1")
    add("(1-D)", None, 1, 1, "0 <= D <= 1")
    add("(1-D)**2", None, 2, 2, "square")
    return items


def evaluate(items, frame):
    """Return one row per measured or imputed cell, one column per descriptor."""
    inputs = {name: frame[name].to_numpy(float) for name in FEATURES}
    distance = inputs["D"]
    if (
        any((values < 0).any() for name, values in inputs.items() if name != "zpred")
        or (distance > 1).any()
    ):
        raise ValueError("Expected nonnegative e, s, f and 0 <= D <= 1")

    # Index by exponent so a stored formula can request any subset in any order.
    powers = {}
    for name, values in inputs.items():
        powers[name] = {1: values, 2: values**2}
        if name != "zpred":
            powers[name][0.5] = np.sqrt(values)
    extra_values = {
        f"sqrt({left}+{right})": np.sqrt(inputs[left] + inputs[right])
        for left, right in itertools.combinations(FEATURES[:-1], 2)
    }
    extra_values.update(
        {
            "sqrt(1+D)": np.sqrt(1 + distance),
            "sqrt(1-D)": np.sqrt(1 - distance),
            "(1-D)": 1 - distance,
            "(1-D)**2": (1 - distance) ** 2,
        }
    )

    columns = []
    for item in items:
        if item["powers"] is None:
            columns.append(extra_values[item["expr"]])
            continue
        factors = [
            powers[name][exponent]
            for name, exponent in zip(FEATURES, item["powers"], strict=True)
            if exponent != 0
        ]
        columns.append(prod(factors))
    matrix = np.column_stack(columns)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite symbolic descriptors")
    return matrix


def scaled_design(descriptors, scales=None):
    """Add the intercept and scale each column by its training RMS.

    This second scaling improves conditioning of the least-squares system.
    It is undone when reporting coefficients. The feature definitions in
    physical units are handled upstream in risk_features.risk_inputs.
    """
    if scales is None:
        rms = np.sqrt(np.mean(descriptors * descriptors, axis=0))
        scales = np.r_[1.0, np.where(rms <= 1e-14, 1.0, rms)]
    design = np.column_stack([np.ones(len(descriptors)), descriptors])
    return design / scales, scales
