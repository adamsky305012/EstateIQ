# Data & Algorithm Report — EstateIQ

## Reproducibility
Run `pip install -r requirements.txt` and then `python -m ml.train`. The first run downloads the public California Housing dataset. The script produces the serialized model, held-out benchmark metrics, descriptive statistics, target distribution, feature importance, and this report's machine-readable source data in `artifacts/`.

## Data preparation
The pipeline replaces positive/negative infinity with missing values, removes duplicate observations, removes rows with missing or invalid target values, and preserves missing predictors for median imputation. Imputation is part of each scikit-learn Pipeline so the median is learned from training data only. The cleaned data is split into 80% training and 20% test subsets with random seed 42.

## Algorithms
1. **RandomForestRegressor:** 180 trees, minimum leaf size 2, all features considered at each split, fixed random seed.
2. **HistGradientBoostingRegressor:** 220 boosting iterations, learning rate 0.08, 24 maximum leaf nodes, L2 regularization 0.15, fixed random seed.

Both approaches use the same median-imputation preprocessing and the same holdout set.

## Evaluation
The training script calculates:
- **MAE:** mean absolute error in $100,000 target units.
- **RMSE:** root mean squared error in $100,000 target units; used as the model-selection criterion.
- **R²:** coefficient of determination on the held-out observations.

The winner is selected by lowest holdout RMSE, then refit on all cleaned observations for the runtime artifact. The holdout metrics remain the benchmark results; they are not recomputed on the full refit.

## Generated artifacts
- `artifacts/model_bundle.joblib` — model pipeline, feature order, target unit, and metadata.
- `artifacts/metrics.json` — dataset metadata and both model scores.
- `artifacts/feature_importance.json` — impurity importance for Random Forest or permutation importance for HistGradientBoosting.
- `artifacts/eda_summary.json` — descriptive statistics.
- `artifacts/eda_target_distribution.png` and `artifacts/feature_importance.png` — visualizations.
- `artifacts/algorithm_report.md` — generated benchmark report.

No numerical model scores are hard-coded in this document. The actual results are generated from the downloaded dataset when the training script is run.
