"""Unit and integration tests for Phase 1 leak-free splitting & artifact integrity."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import ID_COL, MODEL_NUMERIC_COLS, TARGET_COL, engineer_domain_features


def test_leakage_audit_zero_overlap():
    audit = json.loads(Path("artifacts/leakage_audit.json").read_text(encoding="utf-8"))
    assert audit["id_overlap_count"] == 0
    assert audit["leakage_checks"]["zero_id_overlap_passed"] is True
    assert audit["leakage_checks"]["stratification_max_delta"] < 0.005


def test_split_files_disjoint_and_stratified():
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/val.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    assert len(train_df) + len(val_df) + len(test_df) == 7043
    assert set(train_df[ID_COL]).isdisjoint(set(val_df[ID_COL]))
    assert set(train_df[ID_COL]).isdisjoint(set(test_df[ID_COL]))
    assert set(val_df[ID_COL]).isdisjoint(set(test_df[ID_COL]))

    for split in (train_df, val_df, test_df):
        rate = split[TARGET_COL].mean()
        assert 0.25 <= rate <= 0.28


def test_engineered_features_deterministic_and_row_wise():
    df = pd.read_csv("data/processed/test.csv").head(5)
    eng_batch = engineer_domain_features(df)
    eng_single = engineer_domain_features(df.iloc[[2]])
    for col in MODEL_NUMERIC_COLS:
        np.testing.assert_allclose(eng_batch[col].iloc[2], eng_single[col].iloc[0], equal_nan=True)


def test_joblib_and_onnx_artifacts_exist():
    assert Path("artifacts/churn_model_bundle.joblib").exists()
    assert Path("artifacts/churn_model.onnx").exists()
    bundle = joblib.load("artifacts/churn_model_bundle.joblib")
    assert 0.1 < bundle["optimal_threshold"] < 0.9
    assert bundle["fallback_threshold"] == 0.3125
    assert "candidate_models" not in bundle
    assert bundle["fallback_heuristic"] is not None
