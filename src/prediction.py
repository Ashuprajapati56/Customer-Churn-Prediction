import json
import joblib
import pandas as pd
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "tuned_gradient_boosting_pipeline.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

# Load trained model and metadata
model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

THRESHOLD = metadata.get(
    "selected_threshold",
    metadata.get("threshold", 0.35)
)


def predict_churn(customer_data):
    """
    Predict customer churn using the saved ML pipeline.
    customer_data must be a pandas DataFrame.
    """

    if not isinstance(customer_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if customer_data.empty:
        raise ValueError("Customer data cannot be empty.")

    probabilities = model.predict_proba(customer_data)
    churn_probability = float(probabilities[0][1])

    prediction = int(churn_probability >= THRESHOLD)

    if prediction == 1:
        risk = "High Churn Risk"
    else:
        risk = "Low Churn Risk"

    return {
        "prediction": "Churn" if prediction == 1 else "No Churn",
        "churn_probability": round(churn_probability * 100, 2),
        "risk": risk,
        "threshold": THRESHOLD
    }


if __name__ == "__main__":
    print("Model loaded successfully!")
    print("Selected threshold:", THRESHOLD)
    print("Model:", type(model.named_steps["classifier"]).__name__)