import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ---------------- Config ----------------
API_URL = os.getenv("API_URL", "https://loan-default-backend-uzoh.onrender.com"
).rstrip("/")
TIMEOUT = 60

FALLBACK_OPTIONS = {
    "home_ownership": ["MORTGAGE", "OTHER", "OWN", "RENT"],
    "income_verification": ["Not Verified", "Source Verified", "Verified"],
    "loan_purpose": ["car", "credit_card", "debt_consolidation", "educational",
                     "home_improvement", "house", "major_purchase", "medical", "moving",
                     "other", "renewable_energy", "small_business", "vacation", "wedding"],
}

st.set_page_config(page_title="Credit Risk Dashboard", page_icon="🏦", layout="wide")


# ---------------- API helpers ----------------
def safe_json(response):
    try:
        return response.json()
    except ValueError:
        return {"detail": response.text}


def get_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException:
        return None


@st.cache_data(ttl=60)
def get_options():
    try:
        r = requests.get(f"{API_URL}/options", timeout=60)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException:
        return FALLBACK_OPTIONS


def call_predict(payload):
    """(result, error_message) return karta hai. App kabhi crash nahi hoga."""
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=TIMEOUT)
    except requests.exceptions.ConnectionError:
        return None, f"Cannot reach the backend at {API_URL}. Please make sure the FastAPI server is running."
    except requests.exceptions.Timeout:
        return None, "The backend took too long to respond. Please try again."
    except requests.exceptions.RequestException as e:
        return None, f"Request failed: {e}"

    if r.status_code == 422:
        detail = safe_json(r).get("detail", [])
        if isinstance(detail, list):
            msgs = [f"{d.get('loc', ['', '?'])[-1]}: {d.get('msg')}" for d in detail]
        else:
            msgs = [str(detail)]
        return None, "Invalid input:\n\n- " + "\n- ".join(msgs)

    if not r.ok:
        return None, f"Server error ({r.status_code}): {safe_json(r).get('detail')}"

    return r.json(), None


def pretty(name: str) -> str:
    return name.replace("_", " ").title()


def default_index(options, preferred):
    return options.index(preferred) if preferred in options else 0


# ---------------- Sidebar: API status ----------------
with st.sidebar:
    st.header("🔌 API Status")
    health = get_health()
    if health:
        st.success("API Online")
        st.write(f"**Model:** {health['model_name']}")
        st.write(f"**Decision cutoff:** {health['threshold']:.0%}")
    else:
        st.error("API Offline")
        st.caption("Start the backend with:\n\n`uvicorn backend.main:app --reload`")
    st.caption(f"Backend: `{API_URL}`")
    if st.button("🔄 Refresh status"):
        st.cache_data.clear()
        st.rerun()

# ---------------- Main: input form ----------------
st.title("🏦 Credit Risk Dashboard")
st.write("Enter the borrower's details to estimate their risk of default.")

options = get_options()

with st.form("borrower_form"):
    col1, col2 = st.columns(2)
    with col1:
        loan_amount = st.number_input("Loan Amount ($)", min_value=500.0, max_value=40000.0,
                                      value=10000.0, step=500.0)
        annual_income = st.number_input("Annual Income ($)", min_value=4000.0,
                                        max_value=10_000_000.0, value=60000.0, step=1000.0)
        interest_rate = st.slider("Interest Rate (%)", min_value=5.0, max_value=30.0,
                                  value=12.0, step=0.25)
        term_months = st.radio("Loan Term (months)", [36, 60], horizontal=True)
    with col2:
        home_ownership = st.selectbox("Home Ownership", options["home_ownership"],
                                      index=default_index(options["home_ownership"], "RENT"))
        income_verification = st.selectbox("Income Verification", options["income_verification"],
                                           index=default_index(options["income_verification"], "Verified"))
        loan_purpose = st.selectbox("Loan Purpose", options["loan_purpose"],
                                    index=default_index(options["loan_purpose"], "debt_consolidation"),
                                    format_func=pretty)

    submitted = st.form_submit_button("🔍 Predict Risk", type="primary")

if submitted:
    payload = {
        "loan_amount": loan_amount,
        "term_months": term_months,
        "interest_rate": interest_rate,
        "annual_income": annual_income,
        "home_ownership": home_ownership,
        "income_verification": income_verification,
        "loan_purpose": loan_purpose,
    }
    with st.spinner("Assessing risk..."):
        result, error = call_predict(payload)
    st.session_state["result"] = result
    st.session_state["error"] = error

# ---------------- Results ----------------
if st.session_state.get("error"):
    st.error(st.session_state["error"])

res = st.session_state.get("result")
if res:
    st.divider()

    # 1. Decision banner
    tier = res["risk_tier"]
    if res["decision"] == 1:
        st.error(f"### 🚩 HIGH RISK / FLAGGED  ·  Risk Tier: {tier}")
    elif tier == "Medium":
        st.warning(f"### ⚠️ APPROVED, REVIEW RECOMMENDED  ·  Risk Tier: {tier}")
    else:
        st.success(f"### ✅ APPROVED / LOW RISK  ·  Risk Tier: {tier}")

    # 2. Key metrics
    prob, thr = res["default_probability"], res["threshold"]
    derived = res["derived_features"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Default Probability", f"{prob:.1%}",
              delta=f"{(prob - thr) * 100:+.1f} pts vs cutoff", delta_color="inverse")
    m2.metric("Decision Cutoff", f"{thr:.0%}")
    m3.metric("Monthly EMI", f"${derived['monthly_installment']:,.2f}")
    m4.metric("Loan-to-Income", f"{derived['loan_to_income_ratio']:.1%}")

    # 3. SHAP chart
    st.subheader("Why did the model decide this?")
    drivers = pd.DataFrame(res["top_drivers"]).iloc[::-1]      # biggest driver on top
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in drivers["shap_value"]]

    fig = go.Figure(go.Bar(
        x=drivers["shap_value"],
        y=drivers["feature"].map(pretty),
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in drivers["shap_value"]],
        textposition="outside",
    ))
    fig.add_vline(x=0, line_color="gray", line_width=1)
    fig.update_layout(
        xaxis_title="← decreases risk      |      increases risk →",
        height=360, margin=dict(l=10, r=40, t=20, b=40), showlegend=False,
    )
    st.plotly_chart(fig)
    st.caption("🔴 Red bars push this borrower towards default. 🟢 Green bars make default less likely. "
               "Longer bars have a bigger effect.")

    with st.expander("Raw API response"):
        st.json(res)