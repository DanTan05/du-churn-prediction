"""
Streamlit demo app — du Customer Churn Prediction.

Run from the project root:
    streamlit run app/streamlit_app.py

Two tabs:
1. Individual Prediction — pick a customer profile, see churn probability
   with a color-coded risk gauge and the top 3 driving features.
2. Batch Analysis — upload a CSV of customer records, see per-customer
   predictions plus a summary dashboard with revenue-at-risk estimates.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Make src/ importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import basic_clean, TARGET
from src.feature_engineering import engineer_all

MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ARPU_AED = 100.0  # default ARPU for revenue-at-risk calc; user can override

# ---------------------------------------------------------------------------
# Loaders (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_preprocessor():
    return joblib.load(MODELS_DIR / "preprocessor.joblib")


@st.cache_resource
def load_xgb_model():
    return joblib.load(MODELS_DIR / "xgboost.joblib")


@st.cache_resource
def load_rf_model():
    return joblib.load(MODELS_DIR / "random_forest.joblib")


@st.cache_data
def load_feature_names():
    return pd.read_csv(PROCESSED_DIR / "feature_names.csv")["feature"].tolist()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_customer_row(form_values: dict) -> pd.DataFrame:
    """Wrap form values into a one-row DataFrame matching the raw schema."""
    row = pd.DataFrame([form_values])
    row["Churn"] = "No"  # placeholder so basic_clean works
    row = basic_clean(row)
    row = engineer_all(row)
    return row.drop(columns=[TARGET])


def risk_band(prob: float) -> tuple[str, str]:
    if prob >= 0.7:
        return "HIGH", "#d62728"
    if prob >= 0.4:
        return "MEDIUM", "#ff7f0e"
    return "LOW", "#2ca02c"


def gauge(prob: float) -> go.Figure:
    band, color = risk_band(prob)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%"},
            title={"text": f"Churn risk — {band}"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40],  "color": "#e6f4ea"},
                    {"range": [40, 70], "color": "#fff4e6"},
                    {"range": [70, 100],"color": "#fbeaea"},
                ],
            },
        )
    )
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def top_driving_features(model, x_processed: np.ndarray, feature_names: list[str], k: int = 3):
    """
    For tree-based models, multiply global feature importances by the input's
    feature values to surface the most influential active features for *this* prediction.
    """
    importances = model.feature_importances_
    contribution = importances * np.abs(x_processed.ravel())
    idx = np.argsort(contribution)[::-1][:k]
    return [(feature_names[i], float(contribution[i])) for i in idx]


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="du Churn Prediction",
    page_icon="📞",
    layout="wide",
)

st.title("du — Customer Churn Prediction")
st.caption(
    "CSCI323 Modern AI — UOWD · Spring 2026. ML-powered retention support for du telecom."
)

# Sidebar — model selector
with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox(
        "Prediction model",
        options=["XGBoost (recommended)", "Random Forest"],
        index=0,
    )
    arpu = st.number_input("ARPU (AED / month)", min_value=10.0, max_value=500.0, value=ARPU_AED, step=10.0)
    st.markdown("---")
    st.markdown(
        "**Pipeline:** raw input → engineered features → preprocessor → model → probability"
    )

# Lazy load — only the chosen model
preprocessor = load_preprocessor()
feature_names = load_feature_names()
model = load_xgb_model() if "XGBoost" in model_choice else load_rf_model()

tab1, tab2 = st.tabs(["🧍 Individual Prediction", "📊 Batch Analysis"])

# ---------------------------------------------------------------------------
# Tab 1 — Individual Prediction
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Score a single customer")

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col_b:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multi = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_sec = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_bk = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

    with col_c:
        device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    col_d, col_e = st.columns(2)
    with col_d:
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
    with col_e:
        monthly = st.number_input("Monthly Charges (AED)", min_value=0.0, value=70.0, step=5.0)
        total = st.number_input("Total Charges (AED)", min_value=0.0, value=float(monthly * max(tenure, 1)), step=10.0)

    if st.button("Predict churn risk", type="primary"):
        form = {
            "customerID": "demo-0001",
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multi, "InternetService": internet,
            "OnlineSecurity": online_sec, "OnlineBackup": online_bk,
            "DeviceProtection": device, "TechSupport": tech,
            "StreamingTV": tv, "StreamingMovies": movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
        }
        row = make_customer_row(form)
        x_processed = preprocessor.transform(row)
        prob = float(model.predict_proba(x_processed)[0, 1])

        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(gauge(prob), use_container_width=True)
        with c2:
            band, color = risk_band(prob)
            st.markdown(f"### Predicted churn probability: **{prob:.1%}**")
            st.markdown(f"**Risk band:** <span style='color:{color};font-weight:bold'>{band}</span>", unsafe_allow_html=True)

            drivers = top_driving_features(model, x_processed, feature_names, k=3)
            st.markdown("**Top driving features:**")
            for name, score in drivers:
                st.write(f"• `{name}` — contribution score {score:.3f}")

            if band == "HIGH":
                st.error("Recommended action: prioritise retention outreach immediately.")
            elif band == "MEDIUM":
                st.warning("Recommended action: include in next retention campaign batch.")
            else:
                st.success("Low risk — no immediate action needed.")

# ---------------------------------------------------------------------------
# Tab 2 — Batch Analysis
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Score a CSV of customers")
    st.caption(
        "Upload a CSV with the same columns as the IBM Telco dataset (any subset of customerIDs). "
        "Predictions, risk bands, and an aggregate dashboard will appear below."
    )

    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])

    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded)
            st.write(f"Loaded {len(df_in):,} rows")
            st.dataframe(df_in.head(), use_container_width=True)

            df_clean = engineer_all(basic_clean(df_in.assign(Churn="No")))
            df_clean = df_clean.drop(columns=[TARGET])

            X_in = preprocessor.transform(df_clean)
            probs = model.predict_proba(X_in)[:, 1]

            out = df_in.copy()
            out["churn_probability"] = probs
            out["risk_band"] = [risk_band(p)[0] for p in probs]

            st.markdown("### Per-customer predictions")
            st.dataframe(out, use_container_width=True)
            st.download_button(
                "Download predictions as CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )

            st.markdown("### Risk distribution")
            colA, colB, colC = st.columns(3)
            high = (out["risk_band"] == "HIGH").sum()
            med = (out["risk_band"] == "MEDIUM").sum()
            low = (out["risk_band"] == "LOW").sum()
            colA.metric("High risk", f"{high:,}")
            colB.metric("Medium risk", f"{med:,}")
            colC.metric("Low risk", f"{low:,}")

            fig = px.histogram(out, x="churn_probability", nbins=30, color="risk_band",
                               color_discrete_map={"HIGH": "#d62728", "MEDIUM": "#ff7f0e", "LOW": "#2ca02c"})
            fig.update_layout(title="Churn probability distribution", xaxis_title="P(churn)", yaxis_title="Customers")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Estimated revenue at risk")
            churners_predicted = (out["churn_probability"] >= 0.5).sum()
            annual_revenue_at_risk = churners_predicted * arpu * 12
            st.markdown(
                f"- Customers predicted to churn (p ≥ 0.5): **{churners_predicted:,}**\n"
                f"- ARPU: **AED {arpu:.0f}/month**\n"
                f"- Estimated annual revenue at risk: **AED {annual_revenue_at_risk:,.0f}**"
            )

        except Exception as e:
            st.error(f"Failed to process file: {e}")
            st.exception(e)
    else:
        st.info("Upload a CSV to get started. The bundled IBM Telco dataset works as a demo.")
