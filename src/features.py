"""Shared deterministic feature definitions and leak-free preprocessing pipeline.

Used identically across training, evaluation, batch CLI scoring, and online FastAPI
inference to prevent feature-transformation drift between training and serving.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

ID_COL = "customerID"
TARGET_COL = "Churn"

RAW_NUMERIC_COLS: list[str] = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

RAW_CATEGORICAL_COLS: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

RAW_FEATURE_COLS: list[str] = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS

ADDON_SERVICE_COLS: list[str] = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ENGINEERED_NUMERIC_COLS: list[str] = [
    "avg_monthly_charge",
    "charge_over_historical_diff",
    "addon_service_count",
    "is_auto_pay",
]

MODEL_NUMERIC_COLS: list[str] = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
MODEL_CATEGORICAL_COLS: list[str] = RAW_CATEGORICAL_COLS
MODEL_INPUT_COLS: list[str] = MODEL_NUMERIC_COLS + MODEL_CATEGORICAL_COLS


def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly row-wise deterministic features without cross-row state.

    Coerces blank strings in ``TotalCharges`` to ``NaN`` so that imputation is
    performed exclusively by the train-fitted ``SimpleImputer``.
    """
    out = df.copy()

    # Coerce numeric columns cleanly; blank TotalCharges becomes NaN for train-fitted imputer
    for col in RAW_NUMERIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)
        else:
            out[col] = np.nan

    # Cast categoricals cleanly to string (preserving explicit missing token if None/NaN)
    for col in RAW_CATEGORICAL_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("MISSING").astype(str).str.strip()
            out.loc[out[col] == "", col] = "MISSING"
        else:
            out[col] = "MISSING"

    # Row-wise deterministic domain features (zero target or cross-row leakage)
    denom = np.maximum(out["tenure"].to_numpy(dtype=np.float64), 1.0)
    total_charges = out["TotalCharges"].to_numpy(dtype=np.float64)
    monthly_charges = out["MonthlyCharges"].to_numpy(dtype=np.float64)

    avg_monthly = np.where(np.isnan(total_charges), np.nan, total_charges / denom)
    charge_diff = np.where(np.isnan(avg_monthly), np.nan, monthly_charges - avg_monthly)

    addon_count = np.zeros(len(out), dtype=np.float64)
    for svc_col in ADDON_SERVICE_COLS:
        addon_count += (out[svc_col] == "Yes").to_numpy(dtype=np.float64)

    is_auto_pay = (
        out["PaymentMethod"].str.contains("automatic", case=False, na=False).to_numpy(dtype=np.float64)
    )

    out["avg_monthly_charge"] = avg_monthly
    out["charge_over_historical_diff"] = charge_diff
    out["addon_service_count"] = addon_count
    out["is_auto_pay"] = is_auto_pay

    return out[MODEL_INPUT_COLS]


def build_preprocessor() -> ColumnTransformer:
    """Create a leak-free, ONNX-compatible Scikit-Learn ColumnTransformer."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, MODEL_NUMERIC_COLS),
            ("cat", categorical_transformer, MODEL_CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_training_reference_stats(
    raw_train_df: pd.DataFrame, engineered_train_df: pd.DataFrame, n_bins: int = 10
) -> dict[str, Any]:
    """Capture training feature distributions (quantiles, bounds, categories) for drift checks."""
    numeric_stats: dict[str, Any] = {}
    for col in MODEL_NUMERIC_COLS:
        series = engineered_train_df[col].dropna().astype(float)
        if len(series) == 0:
            continue
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(series.to_numpy(), quantiles)
        # Ensure strictly increasing bin edges when features have repeated values (e.g., binary/count)
        unique_edges = np.unique(edges)
        if len(unique_edges) < 3:
            min_v, max_v = float(series.min()), float(series.max())
            if min_v == max_v:
                unique_edges = np.array([min_v - 0.5, min_v + 0.5])
            else:
                unique_edges = np.linspace(min_v, max_v, min(5, len(series.unique()) + 1))
        edges_bounded = unique_edges.copy()
        edges_bounded[0] = -np.inf
        edges_bounded[-1] = np.inf
        counts, _ = np.histogram(series.to_numpy(), bins=edges_bounded)
        props = np.maximum(counts / max(len(series), 1), 1e-6)
        props = props / props.sum()
        numeric_stats[col] = {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
            "median": float(series.median()),
            "min": float(series.min()),
            "max": float(series.max()),
            "p01": float(np.quantile(series, 0.01)),
            "p99": float(np.quantile(series, 0.99)),
            "bin_edges": [float(x) if np.isfinite(x) else ("-inf" if x < 0 else "inf") for x in edges_bounded],
            "bin_proportions": [float(p) for p in props],
        }

    categorical_stats: dict[str, Any] = {}
    for col in MODEL_CATEGORICAL_COLS:
        vc = engineered_train_df[col].astype(str).value_counts(normalize=True)
        categorical_stats[col] = {
            "known_categories": sorted(vc.index.tolist()),
            "proportions": {str(k): float(v) for k, v in vc.items()},
        }

    return {
        "n_train_rows": int(len(raw_train_df)),
        "numeric": numeric_stats,
        "categorical": categorical_stats,
    }


def strip_png_metadata(path: str | Path) -> None:
    """Strip embedded PNG text chunks from generated figures."""
    p = Path(path)
    with Image.open(p) as im:
        clean = Image.fromarray(np.asarray(im))
    clean.save(p, format="PNG", pnginfo=None)
