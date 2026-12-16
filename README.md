# PolyDB-PSI

When a polymer property is missing, how much confidence can you place in its predicted value? [PolyDB](https://www.polydb.cn/) uses TabPFN to fill gaps across 43 polymer properties and assigns each prediction a **Prediction Support Index (PSI)**. You can use the same workflow to fill gaps in your own data.

## Reading a PSI score

Suppose two polymers have predicted glass transition temperatures (Tg) with PSI scores of **0.82** and **0.55**. The first prediction has stronger support and a lower expected error. A score of 0.82 does not mean an 82% chance of being correct.

PolyDB labels predictions as **high** support (PSI ≥ 0.75), **medium** (0.60 ≤ PSI < 0.75) or **low** (PSI < 0.60). To prioritize predictions for a particular property, start with the highest scores.

![PolyDB workflow from repeated TabPFN predictions to symbolic regression and prediction support scores](assets/workflow.png)

## Try the workflow

With Git and Conda installed, run the following commands in a terminal. The [synthetic example](data/demo_properties.csv) includes 150 polymers and runs without the original PolyDB table.

```bash
git clone https://github.com/gebojun/PolyDB-PSI.git
cd PolyDB-PSI
conda env create -f environment.yaml
conda activate polydb-psi
python -m scripts.download_tabpfn
python -m scripts.run --input data/demo_properties.csv
```

The download script verifies the TabPFN v3 checkpoint and reuses a matching local copy. The workflow uses CUDA when available and CPU otherwise.

The example fills 60 gaps across two properties. Open `work/runs/<run_id>/completed.csv` to see the completed table. In `imputed_psi.csv`, filter `property` to `Tg_K` and sort `psi` from highest to lowest to see the best-supported predictions first. Each row gives the predicted value (`y_pred`) and support level (`tier`).

## Use your own data

Use the example CSV as a template. Provide one unique `smiles` string per polymer, use one unit per property and leave missing cells blank. Each target needs at least 100 measurements on valid structures and nonzero variance.

```bash
python -m scripts.run --input data/my_polymers.csv --properties Tg_K Td_K
```

Replace `Tg_K` and `Td_K` with your column names. Choose related properties so that a measurement in one column can help predict a missing value in another. With a single target, TabPFN uses structure alone.

By default, the workflow learns one PSI formula across your selected properties from prediction errors on your own measurements. Add `--published-formula` to reuse the PolyDB coefficients while computing the inputs to the formula from your data.

Each run also saves the formula in `selected_formula.json`, predictions for measured cells in `oof_predictions.csv` and per-property errors in `metrics.csv`. Mean absolute errors use the original property units.

## How PSI works

**Learn from known values.** TabPFN v3 combines structural features (MACCS fingerprints) with measurements of related properties. In five repeats of five-fold cross-validation, each measured value is predicted by a model trained without it. The workflow averages the five predictions for each cell. For measured cells, comparing this out-of-fold (OOF) estimate with the measurement gives the prediction error. For missing cells, the average fills the gap.

**Estimate the error.** A SISSO-style symbolic regression search fits nonnegative formulas to absolute OOF errors scaled by the training standard deviation for each property. Each formula ranks validation predictions from lowest to highest estimated error. The search keeps the formula that gives the lowest average observed error when retaining the top 10%, 20%, and so on up to 100%.

For polymer $i$ and property $j$, the PolyDB formula combines three signals of prediction support.

| Signal | What it measures |
|---|---|
| $e_j$ | How difficult the property is to predict, measured by the root mean squared OOF error on training measurements |
| $s_{ij}$ | How much the five predictions vary, measured by their sample standard deviation |
| $D_{ij}$ | How different the polymer is from its five nearest training neighbours, measured by mean Tanimoto distance across repeats |

Both $e_j$ and $s_{ij}$ are scaled by the standard deviation of the training measurements for property $j$. The estimated normalized absolute error $R_{ij}$ and the corresponding PSI are

$$
R_{ij} \approx 0.042486 + 0.601417 D_{ij} - 0.319698 \sqrt{D_{ij}} + 1.700007 \sqrt{e_j s_{ij}}.
$$

$$
\mathrm{PSI}_{ij} = \frac{1}{1+R_{ij}}.
$$

## Results on PolyDB

On the internal test set of OOF predictions, the median Spearman correlation between PSI and normalized absolute error was **−0.504** across 43 properties.

When we kept the highest-scoring 10% of predictions for each property, the mean normalized absolute error was **0.0835**. Selecting the 10% with the lowest predictive variance gave **0.0946**, compared with **0.3248** for random selection.

See the [per-property correlations](results/psi/error_correlations.csv) and [retention curves](results/psi/retention_curves.csv) for the full results. Reproducing the published formula requires the original PolyDB table with its auxiliary measurements and row order intact.

## Repository structure

| Path | Role in the study |
|---|---|
| `data/demo_properties.csv` | Synthetic example for 150 polymers |
| `scripts/run.py` | Complete workflow for a property table |
| `scripts/impute.py` | TabPFN imputation and OOF prediction |
| `scripts/risk_features.py` | Error normalization and structural neighbourhoods |
| `scripts/sisso/` | Candidate construction, constrained fitting and formula selection |
| `scripts/psi.py` | PSI scoring and support levels |
| `scripts/validate_psi.py` | Error correlations and retention curves |
| `results/` | Aggregate results and full-precision coefficients |
