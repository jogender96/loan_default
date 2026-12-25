import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
LOG_PATH = BASE_DIR / "logs" / "predictions_log.csv"

LOW_RISK_CUTOFF = 0.30     # isse kam = Low; 0.30 se threshold tak = Medium; threshold+ = High


def _dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float)


def calculate_installment(loan_amount, term_months, interest_rate):
    r = interest_rate / 100 / 12
    if r == 0:
        return loan_amount / term_months
    return loan_amount * r / (1 - (1 + r) ** -term_months)


class LoanPredictor:
    def __init__(self):
        self.pipeline = joblib.load(MODEL_DIR / "loan_default_pipeline.pkl")
        self.meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())

        self.model_name = self.meta["model_name"]
        self.threshold = float(self.meta["threshold"])
        self.columns = self.meta["input_columns"]

        self.preprocessor = self.pipeline.named_steps["preprocess"]
        self.classifier = self.pipeline.named_steps["classifier"]
        self.feature_names = [n.split("__", 1)[-1]
                              for n in self.preprocessor.get_feature_names_out()]

        background = joblib.load(MODEL_DIR / "shap_background.pkl")
        if isinstance(background, pd.DataFrame) and set(self.columns).issubset(background.columns):
            background = self.preprocessor.transform(background[self.columns])   # raw rows the
        self.explainer = shap.LinearExplainer(self.classifier, _dense(background))

    # ---------- Feature engineering (Notebook 02 jaisa) ----------
    def build_features(self, raw: dict) -> pd.DataFrame:
        df = pd.DataFrame([raw])

        df["home_ownership"] = df["home_ownership"].str.strip().str.upper().replace({"NONE": "OTHER"})
        df["income_verification"] = df["income_verification"].str.strip()
        df["loan_purpose"] = df["loan_purpose"].str.strip()

        df["monthly_installment"] = round(calculate_installment(
            raw["loan_amount"], raw["term_months"], raw["interest_rate"]), 2)
        df["loan_to_income_ratio"] = df["loan_amount"] / df["annual_income"]
        df["payment_to_income_ratio"] = df["monthly_installment"] * 12 / df["annual_income"]
        df["annual_log"] = np.log1p(df["annual_income"])

        return df[self.columns]            # training wala exact column order

    # ---------- Helpers ----------
    def risk_tier(self, prob: float) -> str:
        if prob >= self.threshold:
            return "High"
        if prob >= LOW_RISK_CUTOFF:
            return "Medium"
        return "Low"

    def top_drivers(self, X: pd.DataFrame, top_n: int = 5) -> list:
        X_t = _dense(self.preprocessor.transform(X))
        sv = np.asarray(self.explainer.shap_values(X_t))[0]
        order = np.argsort(np.abs(sv))[::-1][:top_n]
        return [{
            "feature": self.feature_names[i],
            "shap_value": round(float(sv[i]), 4),
            "effect": "increases risk" if sv[i] > 0 else "decreases risk",
        } for i in order]

    def log(self, raw: dict, prob: float, decision: int, tier: str):
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            row = {"timestamp": datetime.now(timezone.utc).isoformat(), **raw,
                   "probability": round(prob, 4), "decision": decision, "risk_tier": tier}
            new_file = not LOG_PATH.exists()
            with open(LOG_PATH, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        except Exception as e:
            print(f"[log warning] {e}")      # logging fail ho to bhi prediction na ruke

    # ---------- Main ----------
    def predict(self, raw: dict) -> dict:
        X = self.build_features(raw)
        prob = float(self.pipeline.predict_proba(X)[0, 1])
        decision = int(prob >= self.threshold)
        tier = self.risk_tier(prob)

        self.log(raw, prob, decision, tier)

        return {
            "model_name": self.model_name,
            "threshold": self.threshold,
            "default_probability": round(prob, 4),
            "decision": decision,
            "decision_label": "High Risk / Default" if decision else "Approved / Safe",
            "risk_tier": tier,
            "top_drivers": self.top_drivers(X),
            "derived_features": {
                "monthly_installment": round(float(X["monthly_installment"].iloc[0]), 2),
                "loan_to_income_ratio": round(float(X["loan_to_income_ratio"].iloc[0]), 4),
                "payment_to_income_ratio": round(float(X["payment_to_income_ratio"].iloc[0]), 4),
            },
        }






















