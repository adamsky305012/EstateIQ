from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = Path(os.getenv("MODEL_ARTIFACT", ROOT / "artifacts" / "model_bundle.joblib"))
METRICS_PATH = ARTIFACT_PATH.parent / "metrics.json"
IMPORTANCE_PATH = ARTIFACT_PATH.parent / "feature_importance.json"

app = FastAPI(title="EstateIQ API", version="1.0.0",
              description="California Housing median district value inference service.")


class PropertyInput(BaseModel):
    """Strict input contract. Features mirror the public California Housing dataset."""
    model_config = ConfigDict(extra="forbid")
    MedInc: Annotated[float, Field(gt=0, le=20, description="Median income in tens of thousands of USD")]
    HouseAge: Annotated[float, Field(ge=1, le=60)]
    AveRooms: Annotated[float, Field(gt=0, le=150)]
    AveBedrms: Annotated[float, Field(gt=0, le=35)]
    Population: Annotated[float, Field(gt=0, le=40000)]
    AveOccup: Annotated[float, Field(gt=0, le=1250)]
    Latitude: Annotated[float, Field(ge=32, le=42)]
    Longitude: Annotated[float, Field(ge=-125, le=-114)]

    @field_validator("MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude")
    @classmethod
    def finite_values(cls, value: float) -> float:
        if not np.isfinite(value):
            raise ValueError("Value must be a finite number")
        return value


_bundle = None
_metrics = None
_importance = None
if ARTIFACT_PATH.exists():
    _bundle = joblib.load(ARTIFACT_PATH)
if METRICS_PATH.exists():
    _metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
if IMPORTANCE_PATH.exists():
    _importance = json.loads(IMPORTANCE_PATH.read_text(encoding="utf-8"))


@app.get("/healthz")
def healthz():
    return {"status": "ok", "artifact_loaded": _bundle is not None}


@app.get("/metrics")
def metrics():
    if _metrics is None:
        raise HTTPException(status_code=503, detail="Model metrics are not available. Run `python -m ml.train` first.")
    return _metrics


@app.get("/insights")
def insights():
    if _importance is None:
        raise HTTPException(status_code=503, detail="Feature insights are not available. Run `python -m ml.train` first.")
    return {"feature_importance": _importance}


@app.post("/inference")
def inference(payload: PropertyInput):
    if _bundle is None:
        raise HTTPException(status_code=503, detail="Model artifact not found. Run `python -m ml.train` before starting the service.")
    features = _bundle["features"]
    row = [[getattr(payload, feature) for feature in features]]
    prediction = float(_bundle["model"].predict(row)[0])
    prediction = float(np.clip(prediction, 0.0, 5.0001))
    return {
        "prediction": round(prediction, 3),
        "estimated_price_usd": int(round(prediction * 100000)),
        "currency": "USD",
        "unit": "median district house value",
        "model": _bundle["model_name"],
        "disclaimer": "Educational estimate based on 1990 census data; not a current property appraisal.",
    }


static_dir = ROOT / "app" / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(static_dir / "index.html")
