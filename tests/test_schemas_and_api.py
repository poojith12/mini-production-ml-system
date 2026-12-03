"""Unit and integration tests for Pydantic schemas, FastAPI endpoints, edge cases & fallback."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.serving.app import app

VALID_SUBSCRIBER = {
    "customerID": "TEST-1001",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 4.0,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5,
    "TotalCharges": 358.0,
}


def test_health_and_model_info():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["onnx_loaded"] is True

        info = client.get("/model/info")
        assert info.status_code == 200
        info_body = info.json()
        assert "optimal_threshold" in info_body
        assert info_body["cost_matrix"]["assumed_save_rate"] == 0.40
        assert "empirical_save_rate" not in info_body["cost_matrix"]


def test_predict_joblib_and_onnx_parity():
    with TestClient(app) as client:
        r_jb = client.post("/predict", json={"subscriber": VALID_SUBSCRIBER, "backend": "joblib"})
        r_ox = client.post("/predict", json={"subscriber": VALID_SUBSCRIBER, "backend": "onnx"})
        assert r_jb.status_code == 200
        assert r_ox.status_code == 200
        p_jb = r_jb.json()["churn_probability"]
        p_ox = r_ox.json()["churn_probability"]
        assert abs(p_jb - p_ox) < 1e-4
        assert r_jb.json()["churn_prediction"] == r_ox.json()["churn_prediction"]


def test_edge_cases_missing_unseen_and_outliers():
    with TestClient(app) as client:
        # Blank TotalCharges + tenure 0
        r1 = client.post("/predict", json={"subscriber": {**VALID_SUBSCRIBER, "tenure": 0, "TotalCharges": " "}})
        assert r1.status_code == 200
        assert "missing_total_charges_imputed" in r1.json()["warnings"]

        # Unseen category
        r2 = client.post("/predict", json={"subscriber": {**VALID_SUBSCRIBER, "PaymentMethod": "Crypto Wallet"}})
        assert r2.status_code == 200
        assert any("unobserved_category:PaymentMethod" in w for w in r2.json()["warnings"])

        # Extreme numeric outlier
        r3 = client.post("/predict", json={"subscriber": {**VALID_SUBSCRIBER, "MonthlyCharges": 500.0}})
        assert r3.status_code == 200
        assert any("extreme_numeric_outlier:MonthlyCharges" in w for w in r3.json()["warnings"])

        # Null customerID under pandas nullable string dtype must not trigger HTTP 500
        r4 = client.post("/predict", json={"subscriber": {**VALID_SUBSCRIBER, "customerID": None}})
        assert r4.status_code == 200
        assert r4.json()["customer_id"] == "ANONYMOUS"


def _parse_metric(metrics_text: str, name: str) -> float:
    for line in metrics_text.splitlines():
        if line.startswith(f"{name} "):
            return float(line.split()[1])
    raise AssertionError(f"Metric {name} not found")


def test_malformed_payloads_return_422():
    with TestClient(app) as client:
        before_err = _parse_metric(client.get("/metrics").text, "churn_errors_total")
        assert client.post("/predict", json={"subscriber": {**VALID_SUBSCRIBER, "tenure": -5}}).status_code == 422
        assert client.post("/predict", json={"subscriber": {**VALID_SUBSCRIBER, "SeniorCitizen": 3}}).status_code == 422
        assert client.post("/predict", json={"subscriber": {**VALID_SUBSCRIBER, "SeniorCitizen": True}}).status_code == 422
        assert client.post("/predict", json={"subscriber": {**VALID_SUBSCRIBER, "TotalCharges": True}}).status_code == 422
        assert client.post("/predict", json={}).status_code == 422
        after_err = _parse_metric(client.get("/metrics").text, "churn_errors_total")
        assert after_err - before_err == 5.0


def test_graceful_fallback_on_model_failure():
    with TestClient(app) as client:
        r = client.post("/predict?simulate_failure=true", json={"subscriber": VALID_SUBSCRIBER})
        assert r.status_code == 200
        data = r.json()
        assert data["fallback_used"] is True
        assert data["inference_backend"] == "heuristic_fallback"
        assert data["threshold_used"] == 0.3125
        assert 0.0 <= data["churn_probability"] <= 1.0


def test_batch_endpoint_and_prometheus_metrics():
    with TestClient(app) as client:
        r = client.post(
            "/predict/batch",
            json={"subscribers": [VALID_SUBSCRIBER, {**VALID_SUBSCRIBER, "customerID": "TEST-1002", "Contract": "Two year", "tenure": 60}]},
        )
        assert r.status_code == 200
        assert r.json()["count"] == 2

        m = client.get("/metrics")
        assert m.status_code == 200
        assert "churn_requests_total" in m.text
