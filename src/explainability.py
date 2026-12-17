
import shap
import pandas as pd

from src.prediction import model


def explain_prediction(customer_data):

    if not isinstance(customer_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]

    transformed_data = preprocessor.transform(customer_data)

    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(transformed_data)

    return {
        "explainer": explainer,
        "shap_values": shap_values,
        "transformed_data": transformed_data,
        "feature_names": feature_names
    }


print("SHAP module loaded successfully!")
