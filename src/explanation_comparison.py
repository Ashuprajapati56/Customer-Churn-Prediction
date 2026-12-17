
import pandas as pd
import numpy as np
import re


def get_original_feature(feature_name):
    feature_name = str(feature_name)

    # Remove preprocessing prefixes
    feature_name = feature_name.replace("num__", "")
    feature_name = feature_name.replace("cat__", "")

    # Remove one-hot encoded category suffix
    known_columns = [
        "gender", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ]

    for column in known_columns:
        if feature_name.startswith(column + "_"):
            return column

    return feature_name


def compare_explanations(shap_result, lime_result, top_n=10):

    shap_values = np.asarray(shap_result["shap_values"])

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    elif isinstance(shap_result["shap_values"], list):
        shap_values = np.asarray(shap_result["shap_values"][1])

    shap_values = shap_values.reshape(-1)

    shap_df = pd.DataFrame({
        "Feature": shap_result["feature_names"],
        "SHAP Impact": shap_values
    })

    shap_df["Feature"] = shap_df["Feature"].apply(
        get_original_feature
    )

    # Aggregate one-hot encoded SHAP contributions
    shap_df = shap_df.groupby("Feature", as_index=False).agg({
        "SHAP Impact": "sum"
    })

    lime_df = pd.DataFrame(
        lime_result.as_list(label=1),
        columns=["Feature", "LIME Impact"]
    )

    # Extract original feature names from LIME conditions
    def extract_lime_feature(condition):
        for feature in [
            "gender", "SeniorCitizen", "Partner", "Dependents",
            "tenure", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling",
            "PaymentMethod", "MonthlyCharges", "TotalCharges"
        ]:
            if condition.startswith(feature):
                return feature
        return condition

    lime_df["Feature"] = lime_df["Feature"].apply(
        extract_lime_feature
    )

    # Aggregate LIME conditions by original feature
    lime_df = lime_df.groupby("Feature", as_index=False).agg({
        "LIME Impact": "sum"
    })

    comparison = pd.merge(
        shap_df,
        lime_df,
        on="Feature",
        how="inner"
    )

    if comparison.empty:
        return pd.DataFrame(
            columns=[
                "Feature", "SHAP Impact", "LIME Impact",
                "SHAP Direction", "LIME Direction", "Agreement"
            ]
        )

    comparison["SHAP Direction"] = np.where(
        comparison["SHAP Impact"] >= 0,
        "Churn", "No Churn"
    )

    comparison["LIME Direction"] = np.where(
        comparison["LIME Impact"] >= 0,
        "Churn", "No Churn"
    )

    comparison["Agreement"] = np.where(
        comparison["SHAP Direction"] == comparison["LIME Direction"],
        "Agree", "Disagree"
    )

    comparison["Importance"] = comparison["SHAP Impact"].abs()

    comparison = comparison.sort_values(
        "Importance", ascending=False
    ).head(top_n)

    return comparison[
        [
            "Feature", "SHAP Impact", "LIME Impact",
            "SHAP Direction", "LIME Direction", "Agreement"
        ]
    ]


print("Improved Explanation Comparison module loaded successfully!")
