# Analysis guide

The reproducible analysis is implemented in `ml/train.py` so that it can be run in CI or on a clean machine without relying on notebook state.

1. Load California Housing through `sklearn.datasets.fetch_california_housing(as_frame=True)`.
2. Inspect the eight numeric predictors and `MedHouseVal` target.
3. Replace infinite values, remove duplicate rows, and exclude rows with invalid targets. Missing predictors are imputed with the median inside each model pipeline to prevent train/test leakage.
4. Split 80/20 using `random_state=42`.
5. Train Random Forest and HistGradientBoosting regressors.
6. Compare MAE, RMSE, and R² on the same held-out observations; select by lowest RMSE.
7. Refit the selected pipeline on the full cleaned dataset and serialize it.
8. Export descriptive statistics, target distribution, feature importance, and the benchmark metrics.

Run `python -m ml.train` to generate the report files and charts in `artifacts/`.
