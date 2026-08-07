
import joblib
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

st.set_page_config(
    page_title="Churn Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "outputs/models/best_model.pkl"
SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]

# Custom styling
st.markdown("""
<style>
    .stApp {
        background: var(--background-color);
    }
    h1, h2, h3 { font-family: 'Segoe UI', sans-serif; }
    .hero {
        padding: 1.5rem 2rem;
        border-radius: 16px;
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 1.5rem;
    }
    .hero h1 { margin: 0; font-size: 1.9rem; color: var(--text-color); }
    .hero p { margin: 0.3rem 0 0 0; color: var(--text-color); opacity: 0.75; font-size: 0.95rem; }
    .risk-badge {
        display: inline-block;
        padding: 0.4rem 1.1rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.95rem;
        letter-spacing: 0.02em;
    }
    .risk-high   { background: rgba(230, 57, 80, 0.14);  color: #e63950; border: 1px solid rgba(230, 57, 80, 0.35); }
    .risk-medium { background: rgba(201, 138, 5, 0.14);  color: #c98a05; border: 1px solid rgba(201, 138, 5, 0.35); }
    .risk-low    { background: rgba(30, 158, 90, 0.14);  color: #1e9e5a; border: 1px solid rgba(30, 158, 90, 0.35); }
    .factor-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.5rem;
    }
    section[data-testid="stSidebar"] {
        background: var(--secondary-background-color);
        border-right: 1px solid rgba(128,128,128,0.25);
    }
    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def tenure_bucket(tenure: int) -> str:
    if tenure <= 12:
        return "0-12m"
    elif tenure <= 24:
        return "13-24m"
    elif tenure <= 48:
        return "25-48m"
    else:
        return "49-72m"


def build_feature_row(inputs: dict) -> pd.DataFrame:
    row = dict(inputs)
    row["n_services"] = sum(1 for c in SERVICE_COLS if row[c] == "Yes")
    row["tenure_bucket"] = tenure_bucket(row["tenure"])
    safe_tenure = max(row["tenure"], 1)
    row["avg_monthly_spend"] = round(row["TotalCharges"] / safe_tenure, 2)
    row["charges_ratio"] = round(row["MonthlyCharges"] / (row["avg_monthly_spend"] or 1), 2)
    return pd.DataFrame([row])


def risk_level(proba: float):
    if proba >= 0.6:
        return "High risk", "risk-high", "#e63950"
    elif proba >= 0.3:
        return "Medium risk", "risk-medium", "#c98a05"
    else:
        return "Low risk", "risk-low", "#1e9e5a"


def make_gauge(proba: float, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=proba * 100,
        number={"suffix": "%", "font": {"size": 46, "color": "#8a94a3"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#8a94a3", "tickfont": {"color": "#8a94a3"}},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(128,128,128,0.12)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30], "color": "rgba(30,158,90,0.15)"},
                {"range": [30, 60], "color": "rgba(201,138,5,0.15)"},
                {"range": [60, 100], "color": "rgba(230,57,80,0.15)"},
            ],
            "threshold": {
                "line": {"color": "#8a94a3", "width": 3},
                "thickness": 0.85,
                "value": proba * 100,
            },
        },
    ))
    fig.update_layout(
        height=280,
        margin=dict(t=30, b=10, l=30, r=30),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#8a94a3"},
    )
    return fig



st.markdown("""
<div class="hero">
    <h1>Customer Churn Predictor</h1>
    <p>Fill in a customer's profile in the sidebar and get an instant churn risk
    assessment, powered by a tuned XGBoost model with SHAP explainability.</p>
</div>
""", unsafe_allow_html=True)

model = load_model()


with st.sidebar:
    st.header("Customer profile")

    with st.expander("Demographics", expanded=True):
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Has partner", ["No", "Yes"])
        dependents = st.selectbox("Has dependents", ["No", "Yes"])

    with st.expander("Contract & billing", expanded=True):
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["No", "Yes"])
        payment = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly_charges = st.slider("Monthly charges ($)", 18.0, 120.0, 65.0)
        total_charges = st.number_input(
            "Total charges to date ($)", min_value=0.0,
            value=float(monthly_charges * max(tenure, 1)), step=10.0
        )

    with st.expander("Services", expanded=False):
        phone = st.selectbox("Phone service", ["No", "Yes"])
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online security", ["No", "Yes"])
        online_backup = st.selectbox("Online backup", ["No", "Yes"])
        device_protection = st.selectbox("Device protection", ["No", "Yes"])
        tech_support = st.selectbox("Tech support", ["No", "Yes"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
        streaming_movies = st.selectbox("Streaming movies", ["No", "Yes"])

    predict_clicked = st.button(" Predict churn risk", use_container_width=True, type="primary")


if predict_clicked:
    inputs = {
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": multiple_lines,
        "InternetService": internet, "OnlineSecurity": online_security,
        "OnlineBackup": online_backup, "DeviceProtection": device_protection,
        "TechSupport": tech_support, "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
    }
    X_input = build_feature_row(inputs)
    proba = model.predict_proba(X_input)[0, 1]
    label, badge_class, color = risk_level(proba)

    col_gauge, col_stats = st.columns([1.1, 1])

    with col_gauge:
        st.plotly_chart(make_gauge(proba, color), use_container_width=True)
        st.markdown(
            f'<div style="text-align:center;">'
            f'<span class="risk-badge {badge_class}">{label}</span></div>',
            unsafe_allow_html=True,
        )

    with col_stats:
        st.subheader("Quick stats")
        c1, c2 = st.columns(2)
        c1.metric("Tenure", f"{tenure} mo")
        c2.metric("Monthly charge", f"${monthly_charges:.0f}")
        c1.metric("Contract", contract)
        c2.metric("Services", f"{X_input['n_services'].iloc[0]}/8")

    st.divider()
    st.subheader("Why this prediction?")
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_input)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    contrib = (
        pd.Series(shap_values[0], index=feature_names)
        .sort_values(key=abs, ascending=False)
        .head(8)
    )

    clean_names = [n.replace("num__", "").replace("cat__", "").replace("_", " ") for n in contrib.index]
    bar_colors = ["#e63950" if v > 0 else "#1e9e5a" for v in contrib.values]

    fig = go.Figure(go.Bar(
        x=contrib.values[::-1],
        y=clean_names[::-1],
        orientation="h",
        marker_color=bar_colors[::-1],
    ))
    fig.update_layout(
        height=340,
        margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#8a94a3"},
        xaxis={"title": "SHAP value", "gridcolor": "rgba(128,128,128,0.2)", "zerolinecolor": "#8a94a3"},
        yaxis={"gridcolor": "rgba(128,128,128,0.2)"},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "🔴 Red bars push the prediction toward churn · 🟢 Green bars push toward staying · "
        "bar length = strength of the effect for this customer."
    )

else:
    st.info(" Fill in the customer profile in the sidebar, then click **Predict churn risk**.")