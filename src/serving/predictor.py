"""Decoupled inference service supporting Joblib, ONNX Runtime, edge-case warnings & fallback."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from src.features import (
    ID_COL,
    MODEL_CATEGORICAL_COLS,
    MODEL_NUMERIC_COLS,
    engineer_domain_features,
)


class ChurnPredictorService:
    """Thread-safe prediction engine decoupling artifact loading from HTTP/CLI layers."""

    def __init__(
        self,
        joblib_path: str | Path = "artifacts/churn_model_bundle.joblib",
        onnx_path: str | Path = "artifacts/churn_model.onnx",
    ) -> None:
        self.joblib_path = Path(joblib_path)
        self.onnx_path = Path(onnx_path)
        if not self.joblib_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {self.joblib_path}")

        bundle = joblib.load(self.joblib_path)
        self.model_name: str = bundle["model_name"]
        self.model_version: str = bundle["model_version"]
        self.champion_name: str = bundle["champion_name"]
        self.pipeline = bundle["champion_pipeline"]
        self.fallback_heuristic = bundle["fallback_heuristic"]
        self.optimal_threshold: float = float(bundle["optimal_threshold"])
        raw_cost = dict(bundle["cost_matrix"])
        if "empirical_save_rate" in raw_cost and "assumed_save_rate" not in raw_cost:
            raw_cost["assumed_save_rate"] = raw_cost.pop("empirical_save_rate")
        self.cost_matrix: dict[str, Any] = raw_cost
        self.ref_stats: dict[str, Any] = bundle["training_reference_stats"]

        self.ort_session: ort.InferenceSession | None = None
        if self.onnx_path.exists():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self.ort_session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

    def _inspect_edge_cases(self, X_eng: pd.DataFrame) -> list[list[str]]:
        """Detect missing values, unseen categoricals, and >99th percentile numeric outliers."""
        num_ref = self.ref_stats.get("numeric", {})
        cat_ref = self.ref_stats.get("categorical", {})
        all_warnings: list[list[str]] = [[] for _ in range(len(X_eng))]

        for idx in range(len(X_eng)):
            row = X_eng.iloc[idx]
            w: list[str] = []
            if pd.isna(row["TotalCharges"]):
                w.append("missing_total_charges_imputed")
            for col in ("tenure", "MonthlyCharges", "TotalCharges"):
                val = row[col]
                if pd.notna(val) and col in num_ref:
                    p99 = num_ref[col]["p99"]
                    max_tr = num_ref[col]["max"]
                    if float(val) > max(p99 * 1.5, max_tr * 1.1):
                        w.append(f"extreme_numeric_outlier:{col}={float(val):.2f}")
            for col in MODEL_CATEGORICAL_COLS:
                val_str = str(row[col])
                known = cat_ref.get(col, {}).get("known_categories", [])
                if known and val_str not in known:
                    w.append(f"unobserved_category:{col}={val_str}")
            all_warnings[idx] = w
        return all_warnings

    def _score_primary(self, X_eng: pd.DataFrame, backend: str) -> np.ndarray:
        if os.getenv("SIMULATE_MODEL_FAILURE", "0") == "1":
            raise RuntimeError("Simulated primary model scoring failure")

        if backend == "onnx":
            if self.ort_session is None:
                raise RuntimeError("ONNX Runtime session not loaded")
            feed = {
                c: X_eng[c].to_numpy(dtype=np.float32).reshape(-1, 1)
                for c in MODEL_NUMERIC_COLS
            }
            feed.update(
                {
                    c: X_eng[c].astype(str).to_numpy().reshape(-1, 1)
                    for c in MODEL_CATEGORICAL_COLS
                }
            )
            outputs = self.ort_session.run(None, feed)
            return outputs[1][:, 1].astype(np.float64)

        return self.pipeline.predict_proba(X_eng)[:, 1].astype(np.float64)

    def _classify_tier_and_action(self, prob: float, pred: int) -> tuple[str, str]:
        if pred == 0:
            if prob >= self.optimal_threshold * 0.70:
                return "MEDIUM", "MONITOR_PASSIVELY_NO_OFFER"
            return "LOW", "NO_ACTION_RETAINED"
        if prob >= max(0.75, self.optimal_threshold + 0.15):
            return "HIGH", "TRIGGER_PRIORITY_RETENTION_OFFER_$50"
        return "MEDIUM", "TRIGGER_STANDARD_RETENTION_OFFER_$50"

    def predict_dataframe(
        self,
        raw_df: pd.DataFrame,
        backend: str = "joblib",
        force_fallback: bool = False,
    ) -> list[dict[str, Any]]:
        """Score a DataFrame of subscriber records with automatic heuristic fallback."""
        t0 = time.perf_counter()
        X_eng = engineer_domain_features(raw_df)
        warnings_per_row = self._inspect_edge_cases(X_eng)

        fallback_used = False
        used_backend = backend
        try:
            if force_fallback:
                raise RuntimeError("Forced fallback requested")
            probs = self._score_primary(X_eng, backend=backend)
        except Exception as exc:
            fallback_used = True
            used_backend = "heuristic_fallback"
            probs = self.fallback_heuristic.predict_proba(X_eng)[:, 1]
            for w in warnings_per_row:
                w.append(f"fallback_activated:{type(exc).__name__}")

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_row_ms = total_ms / max(len(raw_df), 1)
        customer_ids = (
            raw_df[ID_COL].astype(str).tolist()
            if ID_COL in raw_df.columns
            else [f"ROW_{i}" for i in range(len(raw_df))]
        )

        results: list[dict[str, Any]] = []
        for i in range(len(raw_df)):
            p = float(np.clip(probs[i], 0.0, 1.0))
            pred = int(p >= self.optimal_threshold)
            tier, action = self._classify_tier_and_action(p, pred)
            results.append(
                {
                    "customer_id": customer_ids[i],
                    "churn_probability": round(p, 6),
                    "churn_prediction": pred,
                    "risk_tier": tier,
                    "recommended_action": action,
                    "threshold_used": self.optimal_threshold,
                    "model_version": self.model_version,
                    "inference_backend": used_backend,
                    "fallback_used": fallback_used,
                    "warnings": warnings_per_row[i],
                    "latency_ms": round(per_row_ms, 4),
                }
            )
        return results
