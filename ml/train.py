"""Acquire, clean, analyze, compare and export the California Housing model.

Run once before starting the API: python -m ml.train
The API process never imports or executes this training module.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
RANDOM_STATE = 42


def clean_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Normalize column names, remove duplicate rows, and drop invalid targets.

    Predictor missing values are imputed inside the model pipeline to avoid
    learning preprocessing statistics from the held-out test set.
    """
    data = frame.copy()
    before = len(data)
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.drop_duplicates()
    after_deduplication = len(data)
    data = data.dropna(subset=["MedHouseVal"])
    data = data[data["MedHouseVal"].between(0.0, 5.0001)]
    report = {
        "rows_before": int(before),
        "rows_after": int(len(data)),
        "duplicate_rows_removed": int(before - after_deduplication),
        "rows_removed_for_invalid_target": int(after_deduplication - len(data)),
        "missing_predictor_values": int(data[FEATURES].isna().sum().sum()),
    }
    return data, report


def make_models() -> dict[str, Pipeline]:
    return {
        "RandomForestRegressor": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=180, min_samples_leaf=2,
                                             max_features=1.0, n_jobs=-1,
                                             random_state=RANDOM_STATE)),
        ]),
        "HistGradientBoostingRegressor": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(max_iter=220, learning_rate=0.08,
                                                      max_leaf_nodes=24, l2_regularization=0.15,
                                                      random_state=RANDOM_STATE)),
        ]),
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/5] Downloading California Housing dataset via scikit-learn...")
    housing = fetch_california_housing(as_frame=True)
    frame = housing.frame.copy()
    frame.columns = FEATURES + ["MedHouseVal"]
    print(f"      Retrieved {len(frame):,} rows and {len(FEATURES)} predictors.")

    print("[2/5] Cleaning and validating data...")
    clean, cleaning = clean_data(frame)
    clean.to_csv(DATA_DIR / "california_housing_clean.csv", index=False)
    X, y = clean[FEATURES], clean["MedHouseVal"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    print("[3/5] Training and comparing two approaches...")
    results: dict[str, dict] = {}
    models = make_models()
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        results[name] = {
            "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 4),
            "r2": round(float(r2_score(y_test, predictions)), 4),
        }
        print(f"      {name}: RMSE={results[name]['rmse']:.4f}, R²={results[name]['r2']:.4f}")

    winner = min(results, key=lambda name: results[name]["rmse"])
    print(f"[4/5] Selected {winner}; refitting on all cleaned observations...")
    final_model = make_models()[winner]
    final_model.fit(X, y)
    bundle = {
        "model": final_model,
        "model_name": winner,
        "features": FEATURES,
        "target_unit": "100000 USD",
        "dataset": "California Housing (1990 U.S. Census-derived)",
        "training_rows": int(len(clean)),
        "random_state": RANDOM_STATE,
    }
    joblib.dump(bundle, ARTIFACT_DIR / "model_bundle.joblib", compress=3)

    estimator = final_model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
    else:
        # Permutation importance on the held-out set gives a model-agnostic view.
        from sklearn.inspection import permutation_importance
        winner_for_eval = models[winner]
        perm = permutation_importance(winner_for_eval, X_test, y_test,
                                      n_repeats=5, random_state=RANDOM_STATE,
                                      scoring="neg_root_mean_squared_error", n_jobs=-1)
        importance = perm.importances_mean
    importance_map = {name: round(float(value), 6)
                      for name, value in sorted(zip(FEATURES, importance), key=lambda x: x[1], reverse=True)}

    metrics = {
        "dataset": "California Housing",
        "source": "https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset",
        "observations": int(len(clean)),
        "features": FEATURES,
        "target": "MedHouseVal (units of $100,000; capped at $500,000)",
        "test_size": 0.2,
        "random_state": RANDOM_STATE,
        "selected_model": winner,
        "models": results,
        "cleaning": cleaning,
        "note": "Held-out metrics are from the model comparison before the selected model is refit on all rows.",
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ARTIFACT_DIR / "feature_importance.json").write_text(json.dumps(importance_map, indent=2), encoding="utf-8")
    score_rows = "\n".join(
        f"| {name} | {score['mae']:.4f} | {score['rmse']:.4f} | {score['r2']:.4f} |"
        for name, score in results.items()
    )
    report = (
        "# EstateIQ — Generated Algorithm Report\n\n"
        f"- Dataset: California Housing\n- Clean observations: {len(clean):,}\n"
        f"- Holdout: 20% (random seed {RANDOM_STATE})\n- Selected model: **{winner}**\n\n"
        "## Held-out model comparison\n\n"
        "| Model | MAE | RMSE | R² |\n|---|---:|---:|---:|\n"
        f"{score_rows}\n\n"
        "## Cleaning summary\n\n"
        + "\n".join(f"- {key.replace('_', ' ').capitalize()}: {value}" for key, value in cleaning.items())
        + "\n\nMetrics are calculated on the held-out test split before the selected model is refit on all cleaned observations. "
        "Target values are in units of $100,000 and are capped at $500,000 in the source dataset.\n"
    )
    (ARTIFACT_DIR / "algorithm_report.md").write_text(report, encoding="utf-8")
    summary = clean[FEATURES + ["MedHouseVal"]].describe().round(3).to_dict()
    (ARTIFACT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[5/5] Exporting visual analysis...")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(clean["MedHouseVal"], bins=45, edgecolor="white", alpha=0.9)
    ax.set(title="Distribution of median district house values", xlabel="Value ($100,000 units)", ylabel="District count")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ARTIFACT_DIR / "eda_target_distribution.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    keys, vals = list(importance_map), list(importance_map.values())
    ax.barh(keys[::-1], vals[::-1]); ax.set(title="Model feature importance", xlabel="Importance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ARTIFACT_DIR / "feature_importance.png", dpi=150); plt.close(fig)
    print(f"Done. Model artifact: {ARTIFACT_DIR / 'model_bundle.joblib'}")


if __name__ == "__main__":
    main()
