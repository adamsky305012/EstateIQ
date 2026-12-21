from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

VALID = {
    "MedInc": 8.5, "HouseAge": 25, "AveRooms": 6.2, "AveBedrms": 1.1,
    "Population": 1200, "AveOccup": 2.8, "Latitude": 37.7, "Longitude": -122.4,
}


def test_health_endpoint_is_live():
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_invalid_latitude_returns_422():
    payload = {**VALID, "Latitude": 90}
    response = client.post("/inference", json=payload)
    assert response.status_code == 422


def test_extra_fields_are_rejected():
    payload = {**VALID, "unlisted": 12}
    response = client.post("/inference", json=payload)
    assert response.status_code == 422


def test_missing_field_returns_422():
    payload = {k: v for k, v in VALID.items() if k != "MedInc"}
    assert client.post("/inference", json=payload).status_code == 422


def test_homepage_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "EstateIQ" in response.text


def test_inference_or_clear_artifact_error():
    response = client.post("/inference", json=VALID)
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        assert response.json()["estimated_price_usd"] > 0


def test_non_numeric_field_returns_422():
    payload = {**VALID, "MedInc": "not-a-number"}
    assert client.post("/inference", json=payload).status_code == 422


def test_insights_requires_training_report():
    response = client.get("/insights")
    assert response.status_code in (200, 503)


def test_inference_uses_loaded_artifact(monkeypatch):
    import app.main as service

    class FakeModel:
        def predict(self, rows):
            assert len(rows) == 1 and len(rows[0]) == 8
            return [3.25]

    monkeypatch.setattr(service, "_bundle", {
        "model": FakeModel(),
        "model_name": "TestRegressor",
        "features": ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"],
    })
    response = client.post("/inference", json=VALID)
    assert response.status_code == 200
    assert response.json()["estimated_price_usd"] == 325000
    assert response.json()["model"] == "TestRegressor"
