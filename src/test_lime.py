
print("Starting LIME test...", flush=True)

import pandas as pd
from src.explain_lime import explain_lime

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

print("Customer created!", flush=True)

explanation = explain_lime(customer)

print("\nLIME Explanation Successful!", flush=True)

for feature, weight in explanation.as_list():
    print(feature, ":", round(weight, 4))

explanation.save_to_file("lime_explanation.html")

print("\nLIME HTML saved successfully!")
