"""FastAPI online serving microservice for Telco Customer Churn prediction."""

from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
import json
import logging
import os
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
import numpy as np
import pandas as pd

from src.serving.predictor import ChurnPredictorService
from src.serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("churn_api")


class RuntimeTelemetry:
    """Thread-safe in-memory telemetry store for /health and Prometheus /metrics exposition."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests: int = 0
        self.total_errors: int = 0
        self.fallback_count: int = 0
        self.latencies_ms: deque[float] = deque(maxlen=2000)

    def record(self, latency_ms: float, fallback_used: bool, is_error: bool = False) -> None:
        with self._lock:
            self.total_requests += 1
            if is_error:
                self.total_errors += 1
            if fallback_used:
                self.fallback_count += 1
            self.latencies_ms.append(latency_ms)

    def record_error(self) -> None:
        with self._lock:
            self.total_requests += 1
            self.total_errors += 1

    def snapshot(self) -> tuple[int, int, int, list[float]]:
        with self._lock:
            return (
                self.total_requests,
                self.total_errors,
                self.fallback_count,
                list(self.latencies_ms),
            )


state: dict[str, Any] = {
    "service": None,
    "telemetry": RuntimeTelemetry(),
}


def get_service() -> ChurnPredictorService:
    svc = state.get("service")
    if svc is None:
        svc = ChurnPredictorService(
            joblib_path=os.getenv("MODEL_BUNDLE_PATH", "artifacts/churn_model_bundle.joblib"),
            onnx_path=os.getenv("ONNX_MODEL_PATH", "artifacts/churn_model.onnx"),
        )
        state["service"] = svc
    return svc


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_service()
    yield


app = FastAPI(
    title="Telco Customer Churn Production API",
    description="Leak-free cost-sensitive churn scoring service with Joblib/ONNX backends, schema validation, and heuristic fallback.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> Response:
    tel: RuntimeTelemetry = state["telemetry"]
    tel.record_error()
    logger.warning(
        json.dumps(
            {
                "event": "request_validation_error",
                "path": request.url.path,
                "status_code": 422,
                "error_count": len(exc.errors()),
            }
        )
    )
    return await request_validation_exception_handler(request, exc)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    tel: RuntimeTelemetry = state["telemetry"]
    try:
        svc = get_service()
    except Exception as exc:
        tel.record_error()
        raise HTTPException(status_code=503, detail=f"Model artifact unavailable: {exc}") from exc

    total_req, _, fallback_cnt, _ = tel.snapshot()
    return HealthResponse(
        status="ok",
        model_loaded=True,
        onnx_loaded=svc.ort_session is not None,
        model_name=svc.model_name,
        model_version=svc.model_version,
        champion_name=svc.champion_name,
        optimal_threshold=svc.optimal_threshold,
        total_requests=total_req,
        fallback_count=fallback_cnt,
    )


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    svc = get_service()
    return {
        "model_name": svc.model_name,
        "model_version": svc.model_version,
        "champion_name": svc.champion_name,
        "optimal_threshold": svc.optimal_threshold,
        "cost_matrix": svc.cost_matrix,
        "onnx_available": svc.ort_session is not None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(
    req: PredictRequest,
    simulate_failure: bool = Query(default=False, description="Test graceful fallback when primary model fails."),
) -> PredictResponse:
    t0 = time.perf_counter()
    tel: RuntimeTelemetry = state["telemetry"]
    try:
        svc = get_service()
        row_dict = req.subscriber.model_dump()
        df = pd.DataFrame([row_dict])
        res = svc.predict_dataframe(df, backend=req.backend, force_fallback=simulate_failure)[0]
        total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        res["latency_ms"] = total_ms
    except Exception as exc:
        tel.record_error()
        logger.error(json.dumps({"event": "prediction_unhandled_error", "error": str(exc)}))
        raise

    tel.record(latency_ms=total_ms, fallback_used=res["fallback_used"])
    logger.info(
        json.dumps(
            {
                "event": "prediction_served",
                "customer_id": res["customer_id"],
                "backend": res["inference_backend"],
                "fallback_used": res["fallback_used"],
                "prob": res["churn_probability"],
                "pred": res["churn_prediction"],
                "warnings": res["warnings"],
                "latency_ms": total_ms,
            }
        )
    )
    return PredictResponse(**res)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    t0 = time.perf_counter()
    tel: RuntimeTelemetry = state["telemetry"]
    try:
        svc = get_service()
        rows = [s.model_dump() for s in req.subscribers]
        df = pd.DataFrame(rows)
        preds = svc.predict_dataframe(df, backend=req.backend)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    except Exception as exc:
        tel.record_error()
        logger.error(json.dumps({"event": "batch_prediction_unhandled_error", "error": str(exc)}))
        raise

    any_fallback = any(p["fallback_used"] for p in preds)
    tel.record(latency_ms=elapsed_ms, fallback_used=any_fallback)
    return BatchPredictResponse(
        count=len(preds),
        churn_flagged_count=sum(p["churn_prediction"] for p in preds),
        inference_backend=preds[0]["inference_backend"] if preds else req.backend,
        model_version=svc.model_version,
        elapsed_ms=elapsed_ms,
        predictions=[PredictResponse(**p) for p in preds],
    )


@app.get("/metrics")
def prometheus_metrics() -> Response:
    tel: RuntimeTelemetry = state["telemetry"]
    total_req, total_err, fallback_cnt, lats = tel.snapshot()
    p50 = float(np.percentile(lats, 50)) if lats else 0.0
    p95 = float(np.percentile(lats, 95)) if lats else 0.0
    p99 = float(np.percentile(lats, 99)) if lats else 0.0

    lines = [
        "# HELP churn_requests_total Total inference requests received",
        "# TYPE churn_requests_total counter",
        f"churn_requests_total {total_req}",
        "# HELP churn_errors_total Total failed or validation-rejected (4xx/5xx) inference requests",
        "# TYPE churn_errors_total counter",
        f"churn_errors_total {total_err}",
        "# HELP churn_fallback_total Total requests routed to heuristic fallback",
        "# TYPE churn_fallback_total counter",
        f"churn_fallback_total {fallback_cnt}",
        "# HELP churn_latency_p50_ms 50th percentile request latency in milliseconds",
        "# TYPE churn_latency_p50_ms gauge",
        f"churn_latency_p50_ms {p50:.4f}",
        "# HELP churn_latency_p95_ms 95th percentile request latency in milliseconds",
        "# TYPE churn_latency_p95_ms gauge",
        f"churn_latency_p95_ms {p95:.4f}",
        "# HELP churn_latency_p99_ms 99th percentile request latency in milliseconds",
        "# TYPE churn_latency_p99_ms gauge",
        f"churn_latency_p99_ms {p99:.4f}",
    ]
    return Response(content="\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
