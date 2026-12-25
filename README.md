# 🏦 End-to-End Loan Default Prediction & Credit Risk Dashboard

[![Streamlit App](https://streamlit.io)](https://loan-default-jogender.streamlit.app/)
[![FastAPI Docs](https://shields.io)](https://onrender.com)
[![Python 3.12](https://shields.io)](https://python.org)
[![Scikit-Learn](https://shields.io)](https://scikit-learn.org)

An end-to-end production-ready Machine Learning web application that predicts borrower loan default probability in real time, categorizes credit risk tiers, and explains every model decision using **SHAP (SHapley Additive exPlanations)**.

## 🌐 Live Demo
- **Interactive Dashboard (Frontend):** [https://loan-default-jogender.streamlit.app/](https://loan-default-jogender.streamlit.app/)
- **REST API Swagger UI (Backend):** [https://onrender.com](https://onrender.com)

> **Note:** The backend is hosted on Render's free tier. If inactive for 15+ minutes, the initial request may take ~40–50 seconds to wake up the server.

## 📸 Dashboard Preview
![Credit Risk Dashboard](assets/dashboard.png)

## ✨ Key Features
- **Decoupled Microservice Architecture:** Separate **FastAPI** inference engine on Render and **Streamlit** UI on Streamlit Community Cloud.
- **Custom Decision Threshold (0.45):** Tuned cutoff to better catch high-risk defaulters under class imbalance rather than relying on a naive 0.50 threshold.
- **Model Explainability (SHAP):** Displays top positive and negative feature contributions for every individual borrower prediction.
- **Financial Metrics Calculation:** Automatically computes Monthly EMI and Loan-to-Income (LTI) ratio alongside default probability.

## 🛠️ Tech Stack
- **Machine Learning & Explainability:** Scikit-Learn (`Logistic Regression` Pipeline), SHAP, Pandas, NumPy, Joblib
- **Backend API:** FastAPI, Uvicorn, Pydantic
- **Frontend UI:** Streamlit, Plotly, Requests
- **Deployment:** Render (Backend) & Streamlit Community Cloud (Frontend)

## 📂 Project Structure
```text
loan_default/
├── assets/             # Dashboard screenshots for documentation
├── backend/            # FastAPI app, Pydantic schemas, and ML inference logic
├── frontend/           # Streamlit Credit Risk Dashboard (app.py)
├── models/             # Serialized ML pipeline & threshold metadata
├── notebooks/          # Data cleaning, EDA, feature engineering & model training
├── .python-version     # Pinned Python 3.12 runtime
└── requirements.txt    # Pinned project dependencies
```

## ⚙️ Run Locally

1. **Clone the repository & install dependencies:**
   ```bash
   git clone https://github.com
   cd loan_default
   pip install -r requirements.txt
   ```

2. **Start the FastAPI Backend:**
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

3. **Start the Streamlit Frontend:**
   ```bash
   streamlit run frontend/app.py
   ```
