import os
import gradio as gr
import pandas as pd
import numpy as np
import plotly.express as px

from src.prediction import predict_churn
from src.explainability import explain_prediction
from src.explain_lime import explain_lime
from src.customer_insights import generate_customer_insights
from src.explanation_comparison import (
    compare_explanations,
    get_original_feature
)


# =========================================================
# 1. PREMIUM DASHBOARD CSS
# =========================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --green: #059669;
    --green-dark: #047857;
    --green-light: #ecfdf5;
    --background: #f7f9f8;
    --border: #e8eeeb;
    --text: #17251f;
    --muted: #829088;
}

.gradio-container {
    max-width: 1600px !important;
    margin: auto !important;
    background: var(--background) !important;
    font-family: 'Inter', sans-serif !important;
}

body {
    background: var(--background) !important;
}

#topbar {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 17px 25px;
    margin: 10px 0 24px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 2px 8px rgba(20, 50, 35, 0.025);
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-logo {
    width: 42px;
    height: 42px;
    background: var(--green);
    color: white;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 21px;
    font-weight: 800;
}

.brand-name {
    font-size: 21px;
    font-weight: 800;
    color: var(--text);
}

.brand-sub {
    font-size: 10px;
    color: var(--muted);
    letter-spacing: 1px;
}

.status {
    background: var(--green-light);
    color: var(--green-dark);
    padding: 8px 14px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
}

.page-title {
    font-size: 26px;
    font-weight: 800;
    color: var(--text);
    letter-spacing: -0.8px;
    margin-bottom: 5px;
}

.page-subtitle {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 23px;
}

.panel {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 19px;
    box-shadow: 0 2px 9px rgba(20, 50, 35, 0.025);
}

.panel-title {
    color: var(--text);
    font-size: 16px;
    font-weight: 750;
}

.panel-subtitle {
    color: var(--muted);
    font-size: 12px;
}

.metric-card {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 17px;
    min-height: 95px;
}

.metric-label {
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    margin-bottom: 9px;
}

.metric-value {
    color: var(--text);
    font-size: 23px;
    font-weight: 800;
}

.metric-note {
    color: var(--muted);
    font-size: 10px;
    margin-top: 5px;
}

#prediction-result {
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
}

.result-label {
    color: var(--muted);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .6px;
    text-transform: uppercase;
}

.result-value {
    color: var(--text);
    font-size: 27px;
    font-weight: 800;
    margin: 8px 0;
}

.probability {
    font-size: 36px;
    font-weight: 800;
    color: var(--green);
}

.progress {
    background: #edf2ef;
    height: 9px;
    border-radius: 20px;
    overflow: hidden;
    margin-top: 12px;
}

.progress-fill {
    height: 100%;
    border-radius: 20px;
}

button.primary {
    background: var(--green) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 47px !important;
    font-weight: 700 !important;
}

button.primary:hover {
    background: var(--green-dark) !important;
}

label {
    color: #43534a !important;
    font-weight: 600 !important;
    font-size: 12px !important;
}

.prose {
    color: #43534a !important;
}

.gradio-container .tabs {
    border-bottom: 1px solid var(--border) !important;
}

.gradio-container button[role="tab"] {
    color: var(--muted) !important;
    font-weight: 600 !important;
}

.gradio-container button[role="tab"][aria-selected="true"] {
    color: var(--green) !important;
    border-color: var(--green) !important;
}

.footer {
    text-align: center;
    color: #98a49d;
    font-size: 11px;
    padding: 25px;
}

footer {
    display: none !important;
}
"""


# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def metric_card(label, value, note):
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """


def create_prediction_card(result):

    prediction = result["prediction"]

    probability = float(
        str(result["churn_probability"]).replace("%", "")
    )

    probability = max(0, min(100, probability))

    risk = result["risk"]

    if prediction == "Churn":
        accent = "#dc6b59"
        background = "#fff5f3"
        status = "Customer may leave the service"
    else:
        accent = "#059669"
        background = "#ecfdf5"
        status = "Customer likely to stay"

    return f"""
    <div style="display:flex;justify-content:space-between;
                align-items:center;flex-wrap:wrap;gap:15px;">

        <div>
            <div class="result-label">Prediction Result</div>
            <div class="result-value">{prediction}</div>
            <div style="font-size:12px;color:#829088;">
                {status}
            </div>
        </div>

        <div style="background:{background};color:{accent};
                    border-radius:30px;padding:9px 14px;
                    font-size:11px;font-weight:700;">
            {risk}
        </div>
    </div>

    <div style="margin-top:22px;">
        <div style="display:flex;justify-content:space-between;
                    align-items:center;">
            <span class="result-label">Churn Probability</span>
            <span class="probability" style="color:{accent};">
                {probability:.2f}%
            </span>
        </div>

        <div class="progress">
            <div class="progress-fill"
                 style="width:{probability}%;background:{accent};">
            </div>
        </div>
    </div>
    """


# =========================================================
# 3. MAIN PREDICTION FUNCTION
# =========================================================

def predict_customer(
    gender, SeniorCitizen, Partner, Dependents, tenure,
    PhoneService, MultipleLines, InternetService,
    OnlineSecurity, OnlineBackup, DeviceProtection,
    TechSupport, StreamingTV, StreamingMovies,
    Contract, PaperlessBilling, PaymentMethod,
    MonthlyCharges, TotalCharges
):

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": int(SeniorCitizen),
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": int(tenure),
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": float(MonthlyCharges),
        "TotalCharges": float(TotalCharges)
    }])

    # 1. Prediction
    prediction_result = predict_churn(customer)

    prediction_card = create_prediction_card(prediction_result)

    # 2. SHAP
    shap_result = explain_prediction(customer)

    shap_values = shap_result["shap_values"]

    if isinstance(shap_values, list):
        shap_values = np.asarray(shap_values[1])
    else:
        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            shap_values = shap_values[0, :, 1]
        elif shap_values.ndim == 2:
            shap_values = shap_values[0]

    shap_values = np.asarray(shap_values).reshape(-1)

    shap_df = pd.DataFrame({
        "Feature": shap_result["feature_names"],
        "Impact": shap_values
    })

    shap_df["Feature"] = shap_df["Feature"].apply(
        get_original_feature
    )

    shap_df = shap_df.groupby(
        "Feature", as_index=False
    )["Impact"].sum()

    shap_df["Absolute Impact"] = shap_df["Impact"].abs()

    shap_df = shap_df.sort_values(
        "Absolute Impact", ascending=False
    ).head(10)

    shap_fig = px.bar(
        shap_df.sort_values("Impact"),
        x="Impact",
        y="Feature",
        orientation="h",
        title="SHAP Feature Importance",
        color="Impact",
        color_continuous_scale=[
            "#059669", "#dceee5", "#dc6b59"
        ],
        color_continuous_midpoint=0
    )

    shap_fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter", color="#43534a", size=11),
        title_font_size=16,
        title_font_color="#17251f",
        xaxis_title="SHAP Impact",
        yaxis_title="",
        height=390,
        margin=dict(l=15, r=15, t=55, b=20),
        coloraxis_showscale=False
    )

    # 3. LIME
    lime_result = explain_lime(customer)

    lime_df = pd.DataFrame(
        lime_result.as_list(label=1),
        columns=["Feature", "Impact"]
    )

    lime_fig = px.bar(
        lime_df.sort_values("Impact"),
        x="Impact",
        y="Feature",
        orientation="h",
        title="LIME Local Explanation",
        color="Impact",
        color_continuous_scale=[
            "#059669", "#dceee5", "#dc6b59"
        ],
        color_continuous_midpoint=0
    )

    lime_fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter", color="#43534a", size=11),
        title_font_size=16,
        title_font_color="#17251f",
        xaxis_title="LIME Impact",
        yaxis_title="",
        height=390,
        margin=dict(l=15, r=15, t=55, b=20),
        coloraxis_showscale=False
    )

    # 4. Comparison
    comparison_df = compare_explanations(
        shap_result,
        lime_result,
        top_n=10
    )

    # 5. Customer Insights
    insights = generate_customer_insights(
        customer,
        prediction_result
    )

    risk_md = f"""
### Customer Risk Assessment

| Metric | Value |
|---|---|
| Risk Level | **{insights["Risk Level"]}** |
| Churn Probability | **{insights["Churn Probability"]}** |
| Prediction | **{prediction_result["prediction"]}** |
| Decision Threshold | **{prediction_result["threshold"]}** |
"""

    recommendations_md = """
### Retention Recommendations

Suggested actions based on this customer's profile.
"""

    for i, suggestion in enumerate(
        insights["Recommendations"], 1
    ):
        recommendations_md += f"\n**{i}.** {suggestion}\n\n"

    # KPI values
    probability_text = f'{float(str(prediction_result["churn_probability"]).replace("%", "")):.2f}%'

    risk_text = str(prediction_result["risk"])
    prediction_text = str(prediction_result["prediction"])

    return (
        prediction_card,
        prediction_result,
        risk_md,
        shap_fig,
        lime_fig,
        comparison_df,
        recommendations_md,
        metric_card("CHURN PROBABILITY", probability_text, "Model estimated probability"),
        metric_card("RISK LEVEL", risk_text, "Customer risk classification"),
        metric_card("MODEL PREDICTION", prediction_text, "Final model output"),
        metric_card("DECISION THRESHOLD", str(prediction_result["threshold"]), "Configured model threshold")
    )


# =========================================================
# 4. DASHBOARD INTERFACE
# =========================================================

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="emerald",
        secondary_hue="green",
        neutral_hue="slate"
    ),
    css=CSS,
    title="ChurnAI | Analytics Dashboard"
) as demo:

    # TOP NAVIGATION
    gr.HTML("""
    <div id="topbar">
        <div class="brand">
            <div class="brand-logo">C</div>
            <div>
                <div class="brand-name">ChurnAI</div>
                <div class="brand-sub">CUSTOMER INTELLIGENCE PLATFORM</div>
            </div>
        </div>

        <div class="status">● MODEL ACTIVE</div>
    </div>

    <div class="page-title">Analytics Dashboard</div>

    <div class="page-subtitle">
        Monitor customer behavior, predict churn risk
        and discover actionable retention strategies.
    </div>
    """)

    # KPI CARDS
    gr.Markdown("### Performance Overview")

    with gr.Row():

        kpi_probability = gr.HTML(
            metric_card("CHURN PROBABILITY", "--", "Awaiting analysis")
        )

        kpi_risk = gr.HTML(
            metric_card("RISK LEVEL", "--", "Awaiting analysis")
        )

        kpi_prediction = gr.HTML(
            metric_card("MODEL PREDICTION", "--", "Awaiting analysis")
        )

        kpi_threshold = gr.HTML(
            metric_card("DECISION THRESHOLD", "--", "Model configuration")
        )

    gr.Markdown("")

    # MAIN DASHBOARD
    with gr.Row(equal_height=False):

        # LEFT CUSTOMER FORM
        with gr.Column(scale=1, min_width=300):

            with gr.Group(elem_classes=["panel"]):

                gr.Markdown("### Customer Profile")

                gr.Markdown(
                    "<div class='panel-subtitle'>"
                    "Enter customer information for analysis."
                    "</div>"
                )

                with gr.Accordion("Personal Information", open=True):

                    gender = gr.Dropdown(
                        ["Male", "Female"],
                        value="Male",
                        label="Gender"
                    )

                    SeniorCitizen = gr.Dropdown(
                        [0, 1],
                        value=0,
                        label="Senior Citizen"
                    )

                    Partner = gr.Dropdown(
                        ["Yes", "No"],
                        value="No",
                        label="Partner"
                    )

                    Dependents = gr.Dropdown(
                        ["Yes", "No"],
                        value="No",
                        label="Dependents"
                    )

                with gr.Accordion("Account Information", open=True):

                    tenure = gr.Slider(
                        0, 72,
                        value=12,
                        step=1,
                        label="Tenure (Months)"
                    )

                    Contract = gr.Dropdown(
                        ["Month-to-month", "One year", "Two year"],
                        value="Month-to-month",
                        label="Contract"
                    )

                    PaperlessBilling = gr.Dropdown(
                        ["Yes", "No"],
                        value="Yes",
                        label="Paperless Billing"
                    )

                    PaymentMethod = gr.Dropdown(
                        [
                            "Electronic check",
                            "Mailed check",
                            "Bank transfer (automatic)",
                            "Credit card (automatic)"
                        ],
                        value="Electronic check",
                        label="Payment Method"
                    )

                with gr.Accordion("Subscribed Services", open=False):

                    PhoneService = gr.Dropdown(
                        ["Yes", "No"],
                        value="Yes",
                        label="Phone Service"
                    )

                    MultipleLines = gr.Dropdown(
                        ["Yes", "No", "No phone service"],
                        value="No",
                        label="Multiple Lines"
                    )

                    InternetService = gr.Dropdown(
                        ["DSL", "Fiber optic", "No"],
                        value="Fiber optic",
                        label="Internet Service"
                    )

                    OnlineSecurity = gr.Dropdown(
                        ["Yes", "No", "No internet service"],
                        value="No",
                        label="Online Security"
                    )

                    OnlineBackup = gr.Dropdown(
                        ["Yes", "No", "No internet service"],
                        value="No",
                        label="Online Backup"
                    )

                    DeviceProtection = gr.Dropdown(
                        ["Yes", "No", "No internet service"],
                        value="No",
                        label="Device Protection"
                    )

                    TechSupport = gr.Dropdown(
                        ["Yes", "No", "No internet service"],
                        value="No",
                        label="Tech Support"
                    )

                    StreamingTV = gr.Dropdown(
                        ["Yes", "No", "No internet service"],
                        value="No",
                        label="Streaming TV"
                    )

                    StreamingMovies = gr.Dropdown(
                        ["Yes", "No", "No internet service"],
                        value="No",
                        label="Streaming Movies"
                    )

                with gr.Accordion("Billing Information", open=True):

                    MonthlyCharges = gr.Number(
                        value=70.0,
                        label="Monthly Charges ($)"
                    )

                    TotalCharges = gr.Number(
                        value=840.0,
                        label="Total Charges ($)"
                    )

                predict_btn = gr.Button(
                    "Analyze Customer →",
                    variant="primary",
                    size="lg"
                )

        # RIGHT DASHBOARD
        with gr.Column(scale=2, min_width=400):

            with gr.Group(elem_classes=["panel"]):

                gr.Markdown("### Prediction Overview")

                prediction_card = gr.HTML(
                    value="""
                    <div>
                        <div class="result-label">Prediction Result</div>
                        <div class="result-value">Awaiting Analysis</div>
                        <div style="color:#829088;font-size:12px;">
                            Submit customer details to begin.
                        </div>
                    </div>
                    """,
                    elem_id="prediction-result"
                )

                output = gr.JSON(
                    label="Prediction Details"
                )

            with gr.Group(elem_classes=["panel"]):

                gr.Markdown("### Customer Risk Assessment")

                risk_output = gr.Markdown(
                    "Risk assessment will appear after analysis."
                )

    # EXPLAINABLE AI SECTION
    gr.Markdown("## Explainable AI Analytics")

    gr.Markdown(
        "<div class='page-subtitle'>"
        "Understand why the model predicts customer churn."
        "</div>"
    )

    with gr.Row():

        with gr.Column(scale=1):

            with gr.Group(elem_classes=["panel"]):

                gr.Markdown("### SHAP Analysis")

                shap_chart = gr.Plot(
                    label="SHAP Feature Impact"
                )

        with gr.Column(scale=1):

            with gr.Group(elem_classes=["panel"]):

                gr.Markdown("### LIME Analysis")

                lime_chart = gr.Plot(
                    label="LIME Local Explanation"
                )

    # COMPARISON
    with gr.Group(elem_classes=["panel"]):

        gr.Markdown("## SHAP vs LIME Comparison")

        gr.Markdown(
            "<div class='panel-subtitle'>"
            "Compare feature influence directions identified "
            "by both explainability methods."
            "</div>"
        )

        comparison_output = gr.Dataframe(
            label="Explanation Comparison",
            interactive=False
        )

    # RETENTION STRATEGY
    with gr.Group(elem_classes=["panel"]):

        gr.Markdown("## Customer Retention Strategy")

        recommendations_output = gr.Markdown(
            "Retention recommendations will appear after analysis."
        )

    # FOOTER
    gr.HTML("""
    <div class="footer">
        ChurnAI · Machine Learning · Explainable AI
        <br><br>
        Powered by Gradient Boosting, SHAP and LIME
    </div>
    """)

    # BUTTON EVENT
    predict_btn.click(
        fn=predict_customer,

        inputs=[
            gender, SeniorCitizen, Partner, Dependents, tenure,
            PhoneService, MultipleLines, InternetService,
            OnlineSecurity, OnlineBackup, DeviceProtection,
            TechSupport, StreamingTV, StreamingMovies,
            Contract, PaperlessBilling, PaymentMethod,
            MonthlyCharges, TotalCharges
        ],

        outputs=[
            prediction_card,
            output,
            risk_output,
            shap_chart,
            lime_chart,
            comparison_output,
            recommendations_output,
            kpi_probability,
            kpi_risk,
            kpi_prediction,
            kpi_threshold
        ]
    )


if __name__ == "__main__":

    print("Starting ChurnAI Full Analytics Dashboard...")

    port = int(os.environ.get("PORT", 7860))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )