# EstateIQ — California Housing Price Intelligence

A complete end-to-end machine-learning web application for estimating California district median house values. It includes a reproducible data pipeline, two-model benchmark, serialized model artifact, stateless FastAPI service, responsive browser UI, Docker deployment, tests, and GitHub Actions CI.

> **Dataset note:** California Housing is a real-world dataset derived from the 1990 U.S. Census. It contains 20,640 observations and eight numeric predictors. The target is expressed in units of $100,000 and is capped at $500,000 in the source dataset. This is a learning/demo model, not a current property appraisal.

## Features

- Interactive property estimate form with strict validation.
- FastAPI `POST /inference`, `GET /healthz`, and `GET /metrics` endpoints.
- Random Forest vs. HistGradientBoosting comparison using MAE, RMSE, and R².
- Selects the best model by test RMSE, then exports `model_bundle.joblib` and `metrics.json`.
- Data cleaning report, EDA charts, and feature-importance report.
- Docker Compose, pytest suite, coverage, and GitHub Actions.
- No model training in the runtime API process.

## Architecture

```text
                 OFFLINE / BUILD-TIME PIPELINE
  California Housing source (scikit-learn / StatLib)
                         |
                         v
       ml/train.py -> clean -> split -> compare models
                         |
               model_bundle.joblib + metrics.json
                         |
                         v
                 RUNTIME SERVICE
 Browser UI <----HTTP----> FastAPI (loads artifact once)
                              |  POST /inference
                              |  GET  /healthz
                              |  GET  /metrics
                              v
                         prediction JSON
```

The runtime service only loads the pre-trained artifact. It never downloads data, fits models, or retrains.

```mermaid
flowchart LR
  A[Public California Housing data] --> B[Cleaning and EDA]
  B --> C[Train and compare two regressors]
  C --> D[Serialized model artifact]
  D --> E[Stateless FastAPI service]
  F[Responsive web client] <-->|HTTP JSON| E
  E --> G[Prediction response]
```

## Quick start (local)

Python 3.10+ is recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the real dataset, clean it, compare models, and export the artifact
python -m ml.train

# 4. Start the API + website
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Interactive API docs: http://127.0.0.1:8000/docs.

The first training run needs internet access to download the dataset via scikit-learn. The downloaded raw dataset is cached locally; the resulting model artifact is then used offline by the service.

## Docker

The multi-stage Docker build performs data acquisition and model training in a dedicated **builder stage**, then copies only the serialized artifact into the runtime image. The final API container does not contain or execute training logic. The first build needs internet access to download the dataset.

```bash
docker compose up --build
```

Open http://localhost:8000. To stop: `docker compose down`. For local development, use the separate `python -m ml.train` command before starting Uvicorn.

## API contract

### `POST /inference`

Request body (all fields are required; values must be numeric and within documented bounds):

```json
{
  "MedInc": 8.5,
  "HouseAge": 25,
  "AveRooms": 6.2,
  "AveBedrms": 1.1,
  "Population": 1200,
  "AveOccup": 2.8,
  "Latitude": 37.7,
  "Longitude": -122.4
}
```

Example response:

```json
{
  "prediction": 4.12,
  "estimated_price_usd": 412000,
  "currency": "USD",
  "unit": "median district house value",
  "model": "HistGradientBoostingRegressor",
  "disclaimer": "Educational estimate based on 1990 census data; not a current property appraisal."
}
```

`prediction` is measured in $100,000 units. The API returns HTTP 422 with structured details for invalid input. Additional endpoints:

- `GET /healthz` — liveness and artifact readiness.
- `GET /metrics` — model comparison and dataset metadata.
- `GET /docs` — Swagger/OpenAPI documentation.

## Data & algorithm report

Run `python -m ml.train` or execute `notebooks/california_housing_analysis.ipynb` from the repository root. The script writes:

- `data/processed/california_housing_clean.csv`
- `artifacts/model_bundle.joblib`
- `artifacts/metrics.json`
- `artifacts/feature_importance.json`
- `artifacts/eda_summary.json`
- `artifacts/eda_target_distribution.png`
- `artifacts/feature_importance.png`
- `artifacts/algorithm_report.md`

The benchmark uses a fixed random seed and a held-out test set. Model selection is based on the lowest test RMSE. The selected estimator is then refit on the full cleaned dataset and serialized. Reported benchmark metrics are from the held-out comparison, not from the final refit.

## Tests & quality

```bash
pytest --cov=app --cov-report=term-missing
```

The GitHub Actions workflow installs dependencies, runs the test suite, and enforces a minimum coverage threshold. Push the project to a GitHub repository to activate CI. The project proposal, algorithm report, and defense demo script are in `docs/`; the reproducible Jupyter notebook is `notebooks/california_housing_analysis.ipynb`.

## Suggested repository setup

```bash
git init
git add .
git commit -m "Build EstateIQ housing prediction platform"
git branch -M main
git remote add origin https://github.com/<your-username>/estateiq.git
git push -u origin main
```

Do not submit only a ZIP: the assignment explicitly requires a Git repository.

## Dataset & limitations

- Dataset: [California Housing — scikit-learn documentation](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
- Original source: StatLib; underlying observations are from the 1990 U.S. Census.
- Reference: Pace, R. Kelley and Ronald Barry (1997), *Sparse Spatial Autoregressions*, Statistics & Probability Letters, 33, 291–297.
- Eight predictors describe census block groups, not individual houses. A row is not a property listing.
- Values are historical median district values and the target is capped at $500,000. Do not interpret outputs as current market prices.

## Project structure

```text
estateiq/
├── app/
│   ├── main.py
│   └── static/              # responsive web interface
├── ml/
│   └── train.py             # acquisition, cleaning, EDA, training, evaluation
├── data/                    # downloaded/processed data (generated)
├── artifacts/               # serialized model + reports (generated)
├── tests/
├── notebooks/               # analysis guide
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

The exact request contract is also provided in [`schema.json`](schema.json). `GET /insights` exposes the selected model's feature-importance values for the dashboard.
