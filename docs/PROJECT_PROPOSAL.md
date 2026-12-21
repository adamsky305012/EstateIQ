# Project Proposal — EstateIQ

## Problem statement
Estimating residential property value is difficult when the available information is incomplete. EstateIQ demonstrates a data-driven approach to estimating the median house value for a California census district from its socioeconomic, household, and geographic characteristics. The output is a district-level estimate, not an appraisal of an individual property.

## Dataset
- **Name:** California Housing
- **Source:** scikit-learn dataset loader; original source is StatLib.
- **Reference:** https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset
- **Size:** 20,640 census block-group observations; eight numeric predictors.
- **Target:** `MedHouseVal`, expressed in units of $100,000 and capped at $500,000.
- **Historical context:** observations are derived from the 1990 U.S. Census.

## Proposed solution
Acquire the dataset through scikit-learn, clean duplicate/invalid rows, impute missing predictor values inside a train-only preprocessing pipeline, and compare Random Forest with HistGradientBoosting regression. Select the model with the lowest RMSE on a fixed 20% holdout set. Refit the selected pipeline on the full cleaned dataset and export a portable joblib artifact. A stateless FastAPI service loads the artifact once and exposes validated inference and health endpoints. A responsive web client consumes the API.

## Success criteria (project targets)
- Two distinct regression approaches are trained and compared on the same holdout set.
- MAE, RMSE, and R² are reported; target goal: MAE below 0.55 in $100,000 units and R² above 0.70. These are evaluation goals, not claimed results.
- Invalid request types, missing fields, out-of-range values, and unexpected fields return HTTP 422.
- `GET /healthz` returns a liveness response.
- Runtime inference uses a prebuilt artifact and never trains a model.
- Docker Compose starts the service after the artifact has been generated.
- Automated tests pass and GitHub Actions checks coverage on pushes and pull requests.

## Scope and limitations
The dataset represents census block groups rather than individual property listings. It reflects 1990 conditions and contains a capped target. Results are suitable for an academic demonstration of an ML product lifecycle, not current property pricing or financial decisions.
