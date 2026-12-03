
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TEST_PATH = ROOT / "data" / "processed" / "test_features.csv"


# Load test data
test_df = pd.read_csv(TEST_PATH)

# Load model package twice
bundle1 = joblib.load(MODEL_PATH)
bundle2 = joblib.load(MODEL_PATH)

features1 = bundle1["feature_columns"]
features2 = bundle2["feature_columns"]

# Check feature consistency
assert features1 == features2, "Feature columns do not match!"

X_test1 = test_df[features1]
X_test2 = test_df[features2]

# Generate predictions independently
predictions1 = bundle1["pipeline"].predict(X_test1)
predictions2 = bundle2["pipeline"].predict(X_test2)

# Compare predictions
if np.allclose(predictions1, predictions2):
    print("Repeat predictions match: True")
    print("Model reproducibility verified!")
else:
    raise AssertionError("Repeat predictions do not match!")

print(f"Total predictions compared: {len(predictions1)}")
