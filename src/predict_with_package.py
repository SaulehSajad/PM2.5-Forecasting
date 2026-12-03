
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TEST_PATH = ROOT / "data" / "processed" / "test_features.csv"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = REPORT_DIR / "packaged_predictions.csv"


# Load the packaged model
bundle = joblib.load(MODEL_PATH)

pipeline = bundle["pipeline"]
feature_columns = bundle["feature_columns"]
target_column = bundle["target_column"]


# Load test dataset
test_df = pd.read_csv(TEST_PATH)

# Verify required features
missing_features = [
    col for col in feature_columns
    if col not in test_df.columns
]

if missing_features:
    raise ValueError(f"Missing features: {missing_features}")

# Prepare input features in training order
X_test = test_df[feature_columns]

# Generate predictions without retraining
predictions = pipeline.predict(X_test)

# Prepare output
results = pd.DataFrame({
    "predicted_pm25": predictions
})

if target_column in test_df.columns:
    results["actual_pm25"] = test_df[target_column].values

if "timestamp" in test_df.columns:
    results.insert(0, "timestamp", test_df["timestamp"].values)

# Save predictions
results.to_csv(OUTPUT_PATH, index=False)

print("Packaged model prediction completed!")
print(f"Total predictions: {len(results)}")
print(f"Predictions saved to: {OUTPUT_PATH}")
print("\nFirst five predictions:")
print(results.head())

