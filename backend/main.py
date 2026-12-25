from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from backend.predictor import LoanPredictor
from backend.schemas import (HOME_OPTIONS, PURPOSE_OPTIONS, VERIFICATION_OPTIONS,
                             HealthResponse, LoanApplication, PredictionResponse)

predictor: LoanPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = LoanPredictor()          # server start par ek hi baar model load
    print(f"Loaded {predictor.model_name} | threshold={predictor.threshold}")
    yield


app = FastAPI(title="Loan Default Risk API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": predictor.model_name,
        "threshold": predictor.threshold,
    }

@app.get("/options")
def options():
    return {
        "home_ownership": sorted(HOME_OPTIONS),
        "income_verification": sorted(VERIFICATION_OPTIONS),
        "loan_purpose": sorted(PURPOSE_OPTIONS),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        return predictor.predict(application.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")