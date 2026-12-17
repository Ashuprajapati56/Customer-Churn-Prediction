
print("Starting SHAP test...")

import pandas as pd
from src.explainability import explain_prediction

print("Imports successful!")

customer = pd.DataFrame([{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0
}])

print("Customer data created!")

result = explain_prediction(customer)

print("\nSHAP calculation successful!")
print("Transformed features:", len(result["feature_names"]))
print("SHAP values shape:", result["shap_values"].shape)

