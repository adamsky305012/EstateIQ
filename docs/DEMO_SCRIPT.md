# Live Demonstration Script

1. Show the repository and explain the three layers: offline data/logic, runtime API, and browser interaction.
2. Run `python -m ml.train` to show data acquisition, cleaning, the two model comparisons, evaluation metrics, and artifact export.
3. Run `uvicorn app.main:app --reload` and open `http://127.0.0.1:8000`.
4. Enter a district profile and click **Calculate estimate**. Explain that the browser sends JSON to `POST /inference`; the API loads the already-trained artifact and returns the estimate.
5. Open `http://127.0.0.1:8000/docs` and demonstrate the OpenAPI contract.
6. Call `GET /healthz` and show that the liveness endpoint is independent of model training.
7. Run `python -m pytest --cov=app --cov-report=term-missing` and show the passing tests.
8. Show `.github/workflows/ci.yml` and explain that GitHub Actions runs tests and checks coverage on pushes and pull requests.
9. Optionally run `docker compose up --build` after generating the artifact to demonstrate containerized deployment.

**Important limitation to state during defense:** this dataset represents 1990 census districts, not current individual property listings. The app is a learning prototype, not a current valuation service.
