import json
from pathlib import Path
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator

META_PATH = Path(__file__).resolve().parent.parent / "models" / "model_metadata.json"
_meta = json.loads(META_PATH.read_text())
_cats = _meta.get("categories", {})

HOME_OPTIONS = set(_cats.get("home_ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"]))
VERIFICATION_OPTIONS = set(_cats.get("income_verification",
                                     ["Verified", "Source Verified", "Not Verified"]))
PURPOSE_OPTIONS = set(_cats.get("loan_purpose", [
    "car", "credit_card", "debt_consolidation", "educational", "home_improvement",
    "house", "major_purchase", "medical", "moving", "other", "renewable_energy",
    "small_business", "vacation", "wedding",
]))


class LoanApplication(BaseModel):
    loan_amount: float = Field(..., gt=0, le=40000, description="Loan amount ($)")
    term_months: Literal[36, 60]
    interest_rate: float = Field(..., gt=0, le=35, description="Annual rate in %, e.g. 13.5")
    annual_income: float = Field(..., gt=0, le=10_000_000)
    home_ownership: str
    income_verification: str
    loan_purpose: str

    @field_validator("home_ownership")
    @classmethod
    def clean_home(cls, v: str) -> str:
        v = v.strip().upper()
        if v == "NONE":
            v = "OTHER"
        if v not in HOME_OPTIONS:
            raise ValueError(f"home_ownership must be one of {sorted(HOME_OPTIONS)}")
        return v

    @field_validator("income_verification")
    @classmethod
    def clean_verification(cls, v: str) -> str:
        v = v.strip()
        if v not in VERIFICATION_OPTIONS:
            raise ValueError(f"income_verification must be one of {sorted(VERIFICATION_OPTIONS)}")
        return v

    @field_validator("loan_purpose")
    @classmethod
    def clean_purpose(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in PURPOSE_OPTIONS:
            raise ValueError(f"loan_purpose must be one of {sorted(PURPOSE_OPTIONS)}")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "loan_amount": 10000, "term_months": 36, "interest_rate": 13.5,
                "annual_income": 50000, "home_ownership": "RENT",
                "income_verification": "Verified", "loan_purpose": "debt_consolidation",
            }
        }
    }

class DerivedFeatures(BaseModel):
    monthly_installment: float
    loan_to_income_ratio: float
    payment_to_income_ratio: float

class ShapDriver(BaseModel):
    feature: str
    shap_value: float
    effect: Literal["increases risk", "decreases risk"]


class PredictionResponse(BaseModel):
    model_name: str
    threshold: float
    default_probability: float
    decision: Literal[0, 1]
    decision_label: str
    risk_tier: Literal["Low", "Medium", "High"]
    top_drivers: List[ShapDriver]
    derived_features: DerivedFeatures 


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    threshold: float