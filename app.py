from pathlib import Path
import json
import time
import joblib
import pandas as pd
import psutil
from fastapi import FastAPI, HTTPException, Request
from schemas import StudentInput, PredictionResponse, HealthResponse, MetricsResponse

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "student_risk_pipeline.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"

app = FastAPI(
    title="Student Failure Risk API",
    description="Predicts whether a student is at risk of failing based on student profile and interim academic information.",
    version="1.0.0",
)

process = psutil.Process()
service_metrics = {
    "request_count": 0,
    "total_response_ms": 0.0,
    "min_response_ms": None,
    "max_response_ms": 0.0,
    "max_memory_mb_seen": 0.0,
}

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
model_metadata = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    memory_mb = process.memory_info().rss / (1024 * 1024)

    service_metrics["request_count"] += 1
    service_metrics["total_response_ms"] += elapsed_ms
    service_metrics["max_response_ms"] = max(service_metrics["max_response_ms"], elapsed_ms)
    service_metrics["min_response_ms"] = (
        elapsed_ms if service_metrics["min_response_ms"] is None else min(service_metrics["min_response_ms"], elapsed_ms)
    )
    service_metrics["max_memory_mb_seen"] = max(service_metrics["max_memory_mb_seen"], memory_mb)

    response.headers["X-Response-Time-ms"] = f"{elapsed_ms:.2f}"
    response.headers["X-Memory-MB"] = f"{memory_mb:.2f}"
    return response


@app.get("/", tags=["root"])
def root():
    return {
        "message": "Student Failure Risk API is running.",
        "docs": "/docs",
        "model": model_metadata.get("model_name", "unknown"),
    }


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
def health_check() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=model is not None)


@app.get("/model-info", tags=["model"])
def model_info():
    return model_metadata


@app.get("/metrics", response_model=MetricsResponse, tags=["monitoring"])
def metrics() -> MetricsResponse:
    request_count = service_metrics["request_count"]
    avg_ms = service_metrics["total_response_ms"] / request_count if request_count else 0.0
    current_memory_mb = process.memory_info().rss / (1024 * 1024)
    return MetricsResponse(
        request_count=request_count,
        average_response_ms=round(avg_ms, 2),
        min_response_ms=round(service_metrics["min_response_ms"] or 0.0, 2),
        max_response_ms=round(service_metrics["max_response_ms"], 2),
        current_memory_mb=round(current_memory_mb, 2),
        max_memory_mb_seen=round(service_metrics["max_memory_mb_seen"], 2),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(student: StudentInput) -> PredictionResponse:
    if model is None:
        raise HTTPException(status_code=500, detail="Model file not found. Run train.py first.")

    input_df = pd.DataFrame([student.model_dump()])
    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(probability >= 0.5)
    label = "At Risk" if prediction == 1 else "Not At Risk"

    return PredictionResponse(
        at_risk_prediction=prediction,
        at_risk_label=label,
        failure_probability=round(probability, 4),
        model_name=model_metadata.get("model_name", "GradientBoostingClassifier"),
    )
