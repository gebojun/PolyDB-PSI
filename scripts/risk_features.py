"""Build the error model's inputs from repeat-specific TabPFN predictions.

Each row represents one polymer and one property. The response a is known
only for measured cells. Among the five candidate inputs e, s, D, f and
zpred, the PSI formula uses e, s and D.
"""

import numpy as np
import pandas as pd

from .config import NEIGHBORS, OOF_METRICS, SCOPE, SPLIT_SEED, WORK


def fingerprints(smiles):
    """Return a validity mask for the original rows and MACCS bits for valid rows."""
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys

    valid = np.zeros(len(smiles), dtype=bool)
    rows = []
    for index, structure in enumerate(smiles):
        text = str(structure).strip().replace("[*]", "*")
        molecule = Chem.MolFromSmiles(text) if text else None
        if molecule is not None:
            valid[index] = True
            rows.append(np.asarray(MACCSkeys.GenMACCSKeys(molecule), dtype=np.uint8))
    if not rows:
        raise ValueError("No valid polymer structures")
    return valid, np.stack(rows)


def polymer_split(table, properties=None):
    """Assign each polymer to one secondary partition shared across properties."""
    # All 67 split properties define the eligible polymers. Using only the
    # 43 prediction targets here would change the seeded permutation.
    if properties is None:
        properties = SCOPE["split_properties"]
    columns = table.columns.intersection(properties)
    eligible = np.flatnonzero(table[columns].notna().any(axis=1))
    shuffled = np.random.default_rng(SPLIT_SEED).permutation(eligible)
    train_end = round(0.6 * len(eligible))
    validation_end = train_end + round(0.2 * len(eligible))
    split = np.full(len(table), "unused", dtype=object)
    split[shuffled[:train_end]] = "train"
    split[shuffled[train_end:validation_end]] = "validation"
    split[shuffled[validation_end:]] = "test"
    return split


def neighbors(bits, observed, predictions, fold_ids, device, batch_size=256):
    """Return mean 5NN distance and mean prediction gap in the property's units.

    Similarities depend only on fingerprints. Eligible neighbours change
    with each repeat because each TabPFN model has different training rows.
    """
    import torch

    fingerprints = torch.as_tensor(bits, dtype=torch.float32, device=device)
    estimates = torch.as_tensor(predictions, dtype=torch.float64, device=device)
    folds = torch.as_tensor(fold_ids, device=device)
    reference_rows = torch.as_tensor(np.flatnonzero(observed), device=device)
    if len(reference_rows) < NEIGHBORS:
        raise ValueError("Too few measured structures for the neighbour search")
    reference_bits = fingerprints[reference_rows]
    reference_counts = reference_bits.sum(1)
    # For 167-bit fingerprints this tiny offset resolves equal similarities
    # in input order. Only the unmodified similarities enter the distance.
    tie_offset = (
        torch.arange(len(reference_rows), device=device, dtype=torch.float64) * 1e-13
    )

    distances, gaps = [], []
    for start in range(0, len(bits), batch_size):
        query = slice(start, start + batch_size)
        query_bits = fingerprints[query]
        intersection = query_bits @ reference_bits.T
        union = query_bits.sum(1)[:, None] + reference_counts - intersection
        similarity = torch.where(union > 0, intersection.double() / union.double(), 0.0)

        repeat_distances, repeat_gaps = [], []
        for repeat in range(fold_ids.shape[1]):
            # Exclude the entire held-out fold, including the query itself
            # when it is measured. Missing queries use their assigned fold.
            held_out = folds[reference_rows, repeat] == folds[query, repeat, None]
            ranks = (similarity - tie_offset).masked_fill(held_out, -torch.inf)
            values, positions = ranks.topk(NEIGHBORS, dim=1)
            if not torch.isfinite(values).all():
                raise ValueError("Fewer than five eligible neighbours")

            repeat_distances.append(1 - similarity.gather(1, positions).mean(1))
            # Compare predictions, never the neighbours' measured labels.
            closest = reference_rows[positions]
            neighbor_mean = estimates[closest, repeat].mean(1)
            repeat_gaps.append((estimates[query, repeat] - neighbor_mean).abs())
        distances.append(torch.stack(repeat_distances).mean(0).cpu().numpy())
        gaps.append(torch.stack(repeat_gaps).mean(0).cpu().numpy())
    return np.concatenate(distances), np.concatenate(gaps)


def risk_inputs(target, measurements, predictions, fold_ids, bits, split, device):
    """Calculate the response and five input signals for one property.

    target_sd describes variation across measured training polymers.
    prediction_sd describes variation across repeats for a single polymer.
    Their ratio s allows comparison between properties with different units.
    """
    observed = np.isfinite(measurements)
    training = observed & (split == "train")
    if (split[observed] == "unused").any() or training.sum() < 2:
        raise ValueError(f"Invalid partition for {target}")
    target_sd = measurements[training].std(ddof=1)
    if not target_sd > 0:
        raise ValueError(f"Zero training scale for {target}")

    mean_prediction = predictions.mean(axis=1)
    prediction_sd = predictions.std(axis=1, ddof=1)
    residual = measurements - mean_prediction
    training_rmse = np.sqrt(np.mean(residual[training] ** 2))
    distance, neighbor_gap = neighbors(bits, observed, predictions, fold_ids, device)

    # This is the boundary between physical units and the paper's symbols.
    # D is already dimensionless. Missing measurements leave a undefined.
    return pd.DataFrame(
        {
            "polymer_id": np.arange(len(measurements)),
            "property": target,
            "split": np.where(observed, split, "missing"),
            "y_true": measurements,
            "y_pred": mean_prediction,
            "sd_train": target_sd,
            "a": np.abs(residual) / target_sd,
            "e": training_rmse / target_sd,
            "s": prediction_sd / target_sd,
            "D": distance,
            "f": neighbor_gap / target_sd,
            "zpred": (mean_prediction - measurements[training].mean()) / target_sd,
        }
    )


def feature_tables():
    """Read one property at a time so scoring need not load the entire database."""
    run = WORK / "imputation"
    if not OOF_METRICS.is_file():
        raise FileNotFoundError(
            "Complete the imputation stage with python -m scripts.impute first."
        )
    for target in pd.read_csv(OOF_METRICS)["property"]:
        yield pd.read_parquet(run / f"{target}.parquet")


def observations():
    """Only measured cells have an OOF error for learning or evaluating risk."""
    return pd.concat(
        [table.loc[table.split != "missing"] for table in feature_tables()],
        ignore_index=True,
    )
