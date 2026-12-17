
import lime
import lime.lime_tabular
import pandas as pd
import numpy as np

from pathlib import Path
from src.prediction import model

# Load original training data
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "lime_training_data.csv"

train_data = pd.read_csv(DATA_PATH)
X_train = train_data.drop(columns=["Churn"])

# Identify categorical columns explicitly
categorical_columns = [
    "gender", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

# Create category mappings
category_maps = {}
categorical_features = []
categorical_names = {}

X_encoded = X_train.copy()

for col in categorical_columns:

    categories = sorted(X_train[col].dropna().unique().tolist())

    category_maps[col] = {
        value: index for index, value in enumerate(categories)
    }

    X_encoded[col] = X_train[col].map(category_maps[col])

    index = X_train.columns.get_loc(col)

    categorical_features.append(index)
    categorical_names[index] = [
        str(value) for value in categories
    ]

# Ensure all features are numeric
X_encoded = X_encoded.astype(float)

# Initialize LIME
explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_encoded.values,
    feature_names=X_train.columns.tolist(),
    categorical_features=categorical_features,
    categorical_names=categorical_names,
    class_names=["No Churn", "Churn"],
    mode="classification",
    random_state=42
)


def explain_lime(customer_data):

    if not isinstance(customer_data, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")

    if list(customer_data.columns) != list(X_train.columns):
        raise ValueError("Customer columns do not match training columns")

    # Encode customer categorical values
    customer_encoded = customer_data.copy()

    for col in categorical_columns:

        customer_encoded[col] = customer_encoded[col].map(
            category_maps[col]
        )

        if customer_encoded[col].isna().any():
            raise ValueError(f"Unknown category in {col}")

    customer_encoded = customer_encoded.astype(float)

    # Convert generated LIME samples back to original categories
    def predict_function(data):

        df = pd.DataFrame(data, columns=X_train.columns)

        for col in categorical_columns:

            reverse_map = {
                index: value
                for value, index in category_maps[col].items()
            }

            codes = np.rint(df[col]).astype(int)

            df[col] = codes.map(reverse_map)

            if df[col].isna().any():
                raise ValueError(f"Invalid category generated for {col}")

        return model.predict_proba(df)

    # Generate explanation
    explanation = explainer.explain_instance(
        data_row=customer_encoded.iloc[0].values,
        predict_fn=predict_function,
        num_features=10,
        top_labels=1
    )

    return explanation


print("LIME module loaded successfully!")

