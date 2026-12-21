import pandas as pd
from ml.train import clean_data, FEATURES


def test_clean_data_removes_duplicates_and_invalid_targets():
    row = {feature: 1.0 for feature in FEATURES}
    frame = pd.DataFrame([
        {**row, "MedHouseVal": 2.0},
        {**row, "MedHouseVal": 2.0},
        {**row, "MedHouseVal": None},
        {**row, "MedHouseVal": 6.0},
    ])
    cleaned, report = clean_data(frame)
    assert len(cleaned) == 1
    assert report["duplicate_rows_removed"] == 1
    assert report["rows_removed_for_invalid_target"] == 2


def test_clean_data_keeps_missing_predictors_for_pipeline_imputation():
    row = {feature: 1.0 for feature in FEATURES}
    row["MedInc"] = None
    frame = pd.DataFrame([{**row, "MedHouseVal": 2.0}])
    cleaned, report = clean_data(frame)
    assert len(cleaned) == 1
    assert report["missing_predictor_values"] == 1
