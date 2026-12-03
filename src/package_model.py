
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Project paths
ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "processed" / "train_features.csv"
TEST_PATH = ROOT / "data" / "processed" / "test_features.csv"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "pm25_model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

TARGET = "target_pm25_next_hour"
FINAL_ALPHA = 1.0


def sha256_file(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# Load datasets
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

# Remove rows without target values
train_df = train_df.dropna(subset=[TARGET])
test_df = test_df.dropna(subset=[TARGET])

# Identify numerical features, excluding target and timestamp
feature_columns = [
    column
    for column in train_df.select_dtypes(include=np.number).columns
    if column != TARGET
]

# Verify testing data has all training features
missing_features = [
    column for column in feature_columns
    if column not in test_df.columns
]

if missing_features:
    raise ValueError(f"Missing test features: {missing_features}")

X_train = train_df[feature_columns]
y_train = train_df[TARGET]

X_test = test_df[feature_columns]
y_test = test_df[TARGET]

# Build Ridge Regression pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=FINAL_ALPHA))
])

# Train model
pipeline.fit(X_train, y_train)

# Evaluate model
predictions = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("Model evaluation completed")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

# Package model and configuration
model_bundle = {
    "pipeline": pipeline,
    "feature_columns": feature_columns,
    "target_column": TARGET,
    "model_name": "Ridge",
    "hyperparameters": {"alpha": FINAL_ALPHA}
}

joblib.dump(model_bundle, MODEL_PATH)

# Generate metadata
metadata = {
    "project": "Beijing PM2.5 Forecasting",
    "station": "Aotizhongxin",
    "target_column": TARGET,
    "feature_columns": feature_columns,
    "model_name": "Ridge",
    "hyperparameters": {"alpha": FINAL_ALPHA},
    "training_rows": len(train_df),
    "testing_rows": len(test_df),
    "MAE": float(mae),
    "RMSE": float(rmse),
    "train_sha256": sha256_file(TRAIN_PATH),
    "test_sha256": sha256_file(TEST_PATH),
    "python_version": platform.python_version(),
    "pandas_version": pd.__version__,
    "sklearn_version": sklearn.__version__,
    "joblib_version": joblib.__version__,
    "created_at_utc": datetime.now(timezone.utc).isoformat()
}

with open(METADATA_PATH, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

# Track packaging experiment in MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Beijing_PM25_Forecasting")

with mlflow.start_run(run_name="Final_Ridge_Model_Package") as run:
    mlflow.log_param("model_name", "Ridge")
    mlflow.log_param("alpha", FINAL_ALPHA)
    mlflow.log_param("target", TARGET)

    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)

    mlflow.log_artifact(str(METADATA_PATH), artifact_path="metadata")
    mlflow.log_artifact(str(MODEL_PATH), artifact_path="model_package")

    metadata["mlflow_run_id"] = run.info.run_id

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    mlflow.log_artifact(str(METADATA_PATH), artifact_path="metadata")

print("\nModel packaging completed successfully!")
print(f"Model saved: {MODEL_PATH}")
print(f"Metadata saved: {METADATA_PATH}")
