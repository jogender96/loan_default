# 🏦 Loan Default Prediction & Credit Risk Dashboard

An end-to-end Machine Learning web application that predicts the probability of loan default and helps assess credit risk in real time.

## 🚀 Tech Stack
- **Backend:** FastAPI, Uvicorn, Pydantic
- **Frontend:** Streamlit
- **Machine Learning:** Scikit-Learn, Pandas, NumPy
- **Deployment:** Render (Backend API) & Streamlit Community Cloud (Frontend UI)

## 📂 Project Structure
```text
loan_default/
├── backend/            # FastAPI endpoints, schemas, and ML predictor logic
├── frontend/           # Streamlit Credit Risk Dashboard (app.py)
├── models/             # Trained ML model artifacts
├── logs/               # Prediction logs
├── notebooks/          # Data cleaning, EDA, and model training notebooks
└── requirements.txt    # Project dependencies
```

## ⚙️ Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start FastAPI Backend:**
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

3. **Start Streamlit Frontend:**
   ```bash
   streamlit run frontend/app.py
   ```
