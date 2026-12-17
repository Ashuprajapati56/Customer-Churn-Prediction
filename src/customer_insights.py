
def generate_customer_insights(customer_data, prediction_result):
    probability = prediction_result["churn_probability"]
    risk = prediction_result["risk"]

    suggestions = []

    if customer_data["Contract"].iloc[0] == "Month-to-month":
        suggestions.append(
            "Offer discounts or benefits for switching to a yearly contract."
        )

    if customer_data["OnlineSecurity"].iloc[0] == "No":
        suggestions.append(
            "Offer an Online Security package or a free trial."
        )

    if customer_data["TechSupport"].iloc[0] == "No":
        suggestions.append(
            "Promote technical support services to improve customer satisfaction."
        )

    if customer_data["PaymentMethod"].iloc[0] == "Electronic check":
        suggestions.append(
            "Encourage automatic payment methods for convenient billing."
        )

    if customer_data["tenure"].iloc[0] <= 12:
        suggestions.append(
            "Provide onboarding support and loyalty benefits to new customers."
        )

    if customer_data["MonthlyCharges"].iloc[0] > 70:
        suggestions.append(
            "Review pricing and offer suitable plans or discounts."
        )

    if not suggestions:
        suggestions.append(
            "Maintain service quality and continue monitoring customer satisfaction."
        )

    return {
        "Risk Level": risk,
        "Churn Probability": f"{probability}%",
        "Recommendations": suggestions
    }
