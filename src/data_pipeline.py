"""Phase 1: Ingestion, raw data validation, leak-free stratified splitting & leakage audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.features import (
    ID_COL,
    MODEL_NUMERIC_COLS,
    RAW_FEATURE_COLS,
    TARGET_COL,
    build_preprocessor,
    engineer_domain_features,
)


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw_dataset(url: str, raw_path: Path) -> Path:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        print(f"Downloading dataset from {url} -> {raw_path}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            content = resp.read()
        raw_path.write_bytes(content)
    return raw_path


def run_data_pipeline(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    raw_path = Path(cfg["data"]["raw_path"])
    processed_dir = Path(cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    ensure_raw_dataset(cfg["data"]["dataset_url"], raw_path)
    sha256 = compute_sha256(raw_path)
    raw_df = pd.read_csv(raw_path)

    # Validate expected columns
    expected_cols = {ID_COL, TARGET_COL, *RAW_FEATURE_COLS}
    missing_cols = sorted(expected_cols - set(raw_df.columns))
    if missing_cols:
        raise ValueError(f"Missing expected columns in raw dataset: {missing_cols}")

    # Raw data quality audit before cleaning
    blank_total_charges = int((raw_df["TotalCharges"].astype(str).str.strip() == "").sum())
    duplicate_ids = int(raw_df[ID_COL].duplicated().sum())
    if duplicate_ids > 0:
        raw_df = raw_df.drop_duplicates(subset=[ID_COL], keep="first").reset_index(drop=True)

    # Clean target strictly (Yes -> 1, No -> 0); keep raw TotalCharges blanks as NaN on coerce
    df = raw_df.copy()
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().map({"Yes": 1, "No": 0})
    if df[TARGET_COL].isna().any():
        raise ValueError("Unexpected non-binary values in Churn target column.")
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # Stratified split: 70% Train / 15% Val / 15% Test
    seed = int(cfg["project"]["random_state"])
    train_ratio = float(cfg["data"]["train_ratio"])
    val_ratio = float(cfg["data"]["val_ratio"])
    test_ratio = float(cfg["data"]["test_ratio"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df[TARGET_COL],
        random_state=seed,
    )
    val_rel = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_rel),
        stratify=temp_df[TARGET_COL],
        random_state=seed,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Save canonical splits (keeping customerID for auditability; dropped before model fit)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    # Save unseen batch scoring sample (first N rows of test without target label)
    n_batch = min(int(cfg["data"]["sample_batch_size"]), len(test_df))
    sample_batch_df = test_df.iloc[:n_batch].drop(columns=[TARGET_COL])
    sample_batch_df.to_csv(processed_dir / "sample_batch_unseen.csv", index=False)

    # Explicit Leakage Audit
    train_ids = set(train_df[ID_COL])
    val_ids = set(val_df[ID_COL])
    test_ids = set(test_df[ID_COL])
    id_overlap_count = (
        len(train_ids & val_ids) + len(train_ids & test_ids) + len(val_ids & test_ids)
    )

    # Prove preprocessing parameters are fitted strictly on X_train (and differ from global stats)
    X_train_eng = engineer_domain_features(train_df)
    X_all_eng = engineer_domain_features(df)

    train_prep = build_preprocessor().fit(X_train_eng)
    global_prep = build_preprocessor().fit(X_all_eng)

    train_medians = train_prep.named_transformers_["num"].named_steps["imputer"].statistics_.tolist()
    global_medians = global_prep.named_transformers_["num"].named_steps["imputer"].statistics_.tolist()
    train_scales = train_prep.named_transformers_["num"].named_steps["scaler"].scale_.tolist()

    # Check covariate shift risk if someone naively sorted by tenure instead of stratified split
    tenure_num = pd.to_numeric(df["tenure"], errors="coerce")
    short_tenure_churn = float(df.loc[tenure_num <= 12, TARGET_COL].mean())
    long_tenure_churn = float(df.loc[tenure_num > 48, TARGET_COL].mean())

    audit = {
        "dataset_sha256": sha256,
        "total_rows": int(len(df)),
        "raw_columns": int(raw_df.shape[1]),
        "blank_total_charges_count": blank_total_charges,
        "duplicate_customer_ids_removed": duplicate_ids,
        "global_churn_rate": float(df[TARGET_COL].mean()),
        "splits": {
            "train": {"rows": int(len(train_df)), "churn_rate": float(train_df[TARGET_COL].mean())},
            "val": {"rows": int(len(val_df)), "churn_rate": float(val_df[TARGET_COL].mean())},
            "test": {"rows": int(len(test_df)), "churn_rate": float(test_df[TARGET_COL].mean())},
        },
        "id_overlap_count": int(id_overlap_count),
        "leakage_checks": {
            "zero_id_overlap_passed": id_overlap_count == 0,
            "stratification_max_delta": float(
                max(
                    abs(train_df[TARGET_COL].mean() - val_df[TARGET_COL].mean()),
                    abs(train_df[TARGET_COL].mean() - test_df[TARGET_COL].mean()),
                )
            ),
            "numeric_feature_names": MODEL_NUMERIC_COLS,
            "train_fitted_medians": [round(float(x), 4) for x in train_medians],
            "global_medians_for_comparison": [round(float(x), 4) for x in global_medians],
            "train_fitted_robust_scales": [round(float(x), 4) for x in train_scales],
            "naive_tenure_sort_shift_check": {
                "churn_rate_tenure_le_12m": round(short_tenure_churn, 4),
                "churn_rate_tenure_gt_48m": round(long_tenure_churn, 4),
            },
        },
    }

    audit_path = Path(cfg["artifacts"]["leakage_audit_path"])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(
        f"Data pipeline completed: rows={len(df)}, train={len(train_df)}, "
        f"val={len(val_df)}, test={len(test_df)}, overlap={id_overlap_count}"
    )
    return audit


if __name__ == "__main__":
    run_data_pipeline()
