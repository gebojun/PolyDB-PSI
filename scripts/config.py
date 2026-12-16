"""Input columns, model settings, partitions and PSI thresholds."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Publication tables are read-only inputs to the scripts. Aggregate reruns
# live under results/local/. Per-cell outputs stay under work/.
RESULTS = ROOT / "results"
PSI_FORMULA = RESULTS / "sisso/selected_formula.json"
LOCAL_RESULTS = RESULTS / "local"
WORK = ROOT / "work"
LOCAL_FORMULA = LOCAL_RESULTS / "sisso/selected_formula.json"
OOF_METRICS = LOCAL_RESULTS / "tabpfn/oof_metrics_by_property.csv"

CHECKPOINT = ROOT / "models/tabpfn-v3-regressor-v3_default.ckpt"
CHECKSUM = "311ce18d97e9533d8585eaadafe040fbdd8070533209ed8696641dadc97a7301"
TABPFN_VERSION = "8.0.8"

# TabPFN partitions observed cells separately for each target.
SEEDS = (42, 43, 44, 45, 46)
FOLDS = 5
MIN_OBSERVED = 100
NEIGHBORS = 5

# The error model partitions polymers once across all properties.
SPLIT_SEED = 20261119
INNER_SEEDS = (71, 72, 73, 74, 75)
HIGH, MID = 0.75, 0.60
COVERAGE = tuple(range(10, 101, 10))  # Percent retained, from lowest to highest risk.

SCOPE = json.loads((ROOT / "scripts/property_scope.json").read_text(encoding="utf-8"))
# Keep the training column order. Some properties are predictors only.
AUXILIARY_COLUMNS = {
    target: [column for column in SCOPE["categories"][category] if column != target]
    for target, category in SCOPE["targets"].items()
}


def default_device():
    """Use CUDA when available and the CPU otherwise."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
