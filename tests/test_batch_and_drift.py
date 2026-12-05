"""Tests for Batch CLI scoring and PSI/KS/Chi-Square drift monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.monitoring import run_drift_monitoring
from src.serving.predict_batch import run_batch_scoring


def test_batch_cli_scoring(tmp_path: Path):
    out_csv = tmp_path / "batch_out.csv"
    summary = run_batch_scoring(
        input_path="data/processed/sample_batch_unseen.csv",
        output_path=out_csv,
        backend="joblib",
    )
    assert out_csv.exists()
    df_out = pd.read_csv(out_csv)
    assert len(df_out) == 200
    assert summary["rows_scored"] == 200
    assert set(["customerID", "churn_probability", "churn_prediction", "risk_tier"]).issubset(df_out.columns)


def test_drift_monitoring_regimes(tmp_path: Path):
    drift_json = tmp_path / "drift_report.json"
    drift_png = tmp_path / "drift_monitoring_simulation.png"
    report = run_drift_monitoring(report_path=drift_json, plot_path=drift_png)
    assert drift_json.exists()
    assert drift_png.exists()
    regimes = {r["window_name"]: r for r in report["regimes"]}
    assert regimes["Regime 1: Nominal Holdout"]["overall_status"] == "NOMINAL"
    assert regimes["Regime 2: Price Inflation Shift"]["overall_status"] == "WARNING"
    assert regimes["Regime 3: Severe Acquisition Shift"]["overall_status"] == "CRITICAL_RETRAIN"
    assert regimes["Regime 3: Severe Acquisition Shift"]["retraining_triggered"] is True
    assert "chi2_significant" in regimes["Regime 3: Severe Acquisition Shift"]["categorical_drift"]["Contract"]

    stream = {w["window_id"]: w for w in report["rolling_stream"]}
    assert len(stream) == 6
    assert stream["W1"]["overall_status"] == "NOMINAL"
    assert stream["W3"]["overall_status"] == "WARNING"
    assert stream["W4"]["overall_status"] == "WARNING"
    assert stream["W5"]["retraining_triggered"] is True
    assert stream["W6"]["retraining_triggered"] is True
    assert stream["W6"]["delayed_kpi_alert"] is True
