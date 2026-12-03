"""Pydantic v2 input/output contracts for the Churn Prediction REST API."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SubscriberFeatures(BaseModel):
    """Strict request schema for a single subscriber record.

    - Numeric bounds reject physically invalid inputs (e.g., negative tenure or charges) with HTTP 422.
    - TotalCharges accepts float, blank string (''), or None so brand-new tenure=0 subscribers
      are cleanly coerced to None and imputed by the train-fitted median imputer.
    - Categorical fields accept strings so unseen production categories are flagged as warnings
      and gracefully ignored by OneHotEncoder(handle_unknown='ignore') rather than crashing.
    """

    model_config = ConfigDict(extra="forbid")

    customerID: Optional[str] = Field(default="ANONYMOUS", max_length=64)
    gender: str = Field(..., min_length=1, max_length=64)
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str = Field(..., min_length=1, max_length=64)
    Dependents: str = Field(..., min_length=1, max_length=64)
    tenure: float = Field(..., ge=0.0, le=120.0)
    PhoneService: str = Field(..., min_length=1, max_length=64)
    MultipleLines: str = Field(..., min_length=1, max_length=64)
    InternetService: str = Field(..., min_length=1, max_length=64)
    OnlineSecurity: str = Field(..., min_length=1, max_length=64)
    OnlineBackup: str = Field(..., min_length=1, max_length=64)
    DeviceProtection: str = Field(..., min_length=1, max_length=64)
    TechSupport: str = Field(..., min_length=1, max_length=64)
    StreamingTV: str = Field(..., min_length=1, max_length=64)
    StreamingMovies: str = Field(..., min_length=1, max_length=64)
    Contract: str = Field(..., min_length=1, max_length=64)
    PaperlessBilling: str = Field(..., min_length=1, max_length=64)
    PaymentMethod: str = Field(..., min_length=1, max_length=64)
    MonthlyCharges: float = Field(..., ge=0.0, le=2000.0)
    TotalCharges: Optional[Union[float, str]] = Field(default=None)

    @field_validator("customerID", mode="before")
    @classmethod
    def normalize_customer_id(cls, v: Any) -> str:
        if v is None:
            return "ANONYMOUS"
        if isinstance(v, bool):
            raise ValueError("customerID must be a string, not a boolean")
        s = str(v).strip()
        return s if s else "ANONYMOUS"

    @field_validator("SeniorCitizen", "tenure", "MonthlyCharges", mode="before")
    @classmethod
    def reject_booleans_for_numeric(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Boolean value is not valid for numeric/binary subscriber attributes")
        return v

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def coerce_total_charges(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("TotalCharges must be numeric or blank/null, not a boolean")
        if isinstance(v, str):
            stripped = v.strip()
            if stripped == "" or stripped.lower() in {"nan", "null", "none"}:
                return None
            try:
                val = float(stripped)
            except ValueError as exc:
                raise ValueError("TotalCharges must be numeric or blank/null") from exc
        elif isinstance(v, (int, float)):
            val = float(v)
        else:
            raise ValueError("TotalCharges must be a number or null")

        if math.isnan(val):
            return None
        if math.isinf(val) or val < 0.0 or val > 100000.0:
            raise ValueError("TotalCharges must be finite and between 0.0 and 100000.0")
        return val


class PredictRequest(BaseModel):
    subscriber: SubscriberFeatures
    backend: Literal["joblib", "onnx"] = "joblib"


class PredictResponse(BaseModel):
    customer_id: str
    churn_probability: float
    churn_prediction: int
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    recommended_action: str
    threshold_used: float
    model_version: str
    inference_backend: str
    fallback_used: bool
    warnings: list[str]
    latency_ms: float


class BatchPredictRequest(BaseModel):
    subscribers: list[SubscriberFeatures] = Field(..., min_length=1, max_length=2000)
    backend: Literal["joblib", "onnx"] = "joblib"


class BatchPredictResponse(BaseModel):
    count: int
    churn_flagged_count: int
    inference_backend: str
    model_version: str
    elapsed_ms: float
    predictions: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    onnx_loaded: bool
    model_name: str
    model_version: str
    champion_name: str
    optimal_threshold: float
    total_requests: int
    fallback_count: int
