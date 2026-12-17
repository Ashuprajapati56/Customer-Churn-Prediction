
import matplotlib.pyplot as plt
import shap

from src.test_shap import customer
from src.explainability import explain_prediction

# Generate SHAP explanation
result = explain_prediction(customer)

shap_values = result["shap_values"]
feature_names = result["feature_names"]

# Convert SHAP values into a DataFrame
shap_df = shap_values[0]

# Get top 15 important features
importance = sorted(
    zip(feature_names, shap_df),
    key=lambda x: abs(x[1]),
    reverse=True
)[:15]

names = [item[0] for item in importance]
values = [item[1] for item in importance]

# Plot
plt.figure(figsize=(10, 7))
plt.barh(names[::-1], values[::-1])
plt.axvline(0, linewidth=1)
plt.xlabel("SHAP Value")
plt.title("Top 15 Features Affecting Customer Churn")
plt.tight_layout()

plt.savefig("shap_explanation.png", dpi=300)
plt.show()

print("SHAP visualization saved successfully!")
