"""FastAPI app: prediction endpoints + the dashboard frontend.

Run with:  uvicorn api.main:app --reload
Then open  http://127.0.0.1:8000        (dashboard)
      or   http://127.0.0.1:8000/docs   (interactive API docs)
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles

from api.schemas import BatchRequest, BatchResponse, CustomerInput, PredictionResponse
from api.storage import PredictionStore
from churn.config import FIGURES_DIR, METRICS_PATH, MODEL_PATH, PREDICTIONS_DB_PATH, ROOT_DIR
from churn.predict import ChurnPredictor

FRONTEND_DIR = ROOT_DIR / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at start-up, not on every request.
    app.state.predictor = ChurnPredictor(os.getenv("CHURN_MODEL_PATH", MODEL_PATH))
    app.state.store = PredictionStore(os.getenv("CHURN_DB_PATH", PREDICTIONS_DB_PATH))
    app.state.metrics_path = Path(os.getenv("CHURN_METRICS_PATH", METRICS_PATH))
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a telecom customer is likely to churn.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/api/health")
def health(request: Request):
    return {"status": "ok", "model": request.app.state.predictor.model_name}


@app.get("/api/model")
def model_info(request: Request):
    p: ChurnPredictor = request.app.state.predictor
    return {
        "name": p.model_name,
        "label": p.model_label,
        "threshold": p.threshold,
        "trained_at": p.trained_at,
        "feature_options": p.feature_options,
    }


@app.get("/api/metrics")
def metrics(request: Request):
    path: Path = request.app.state.metrics_path
    if not path.exists():
        raise HTTPException(404, "No metrics found. Run `python -m churn.train` first.")
    return json.loads(path.read_text())


@app.post("/api/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput, request: Request):
    p: ChurnPredictor = request.app.state.predictor
    data = customer.model_dump()
    result = p.predict_one(data)
    request.app.state.store.add(data, result, p.model_name)
    return {**result, "model": p.model_label}


@app.post("/api/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):
    p: ChurnPredictor = request.app.state.predictor
    results = p.predict([c.model_dump() for c in batch.customers])
    return {"predictions": [{**r, "model": p.model_label} for r in results]}


@app.get("/api/predictions")
def recent_predictions(request: Request, limit: int = Query(20, ge=1, le=200)):
    return request.app.state.store.recent(limit)


# Static files last so they never shadow the /api routes.
app.mount("/figures", StaticFiles(directory=FIGURES_DIR), name="figures")
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
