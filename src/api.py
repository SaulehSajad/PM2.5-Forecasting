
from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not METADATA_PATH.exists():
    raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

bundle = joblib.load(MODEL_PATH)

pipeline = bundle["pipeline"]
feature_columns = bundle["feature_columns"]
target_column = bundle["target_column"]

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)


class PredictionRequest(BaseModel):
    features: dict[str, float | None]


class PredictionResponse(BaseModel):
    predicted_pm25_next_hour: float
    target_column: str
    model_name: str
    station: str
    forecast_horizon: str


app = FastAPI(
    title="Beijing PM2.5 Prediction API",
    description="Predict PM2.5 one hour ahead using the Aotizhongxin model package.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Beijing PM2.5 Prediction API is running",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None,
        "station": metadata.get("station"),
        "target": target_column,
        "number_of_features": len(feature_columns)
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    input_features = request.features

    missing_features = [
        col for col in feature_columns if col not in input_features
    ]

    unexpected_features = [
        col for col in input_features if col not in feature_columns
    ]

    if missing_features or unexpected_features:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing_features,
                "unexpected_features": unexpected_features
            }
        )

    ordered_features = {
        col: input_features[col] for col in feature_columns
    }

    input_df = pd.DataFrame([ordered_features])

    prediction = float(pipeline.predict(input_df)[0])

    return {
        "predicted_pm25_next_hour": prediction,
        "target_column": target_column,
        "model_name": bundle["model_name"],
        "station": metadata.get("station", "Aotizhongxin"),
        "forecast_horizon": "1 hour"
    }
