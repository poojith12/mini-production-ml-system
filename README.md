# Mini Production ML System — Telco Customer Churn Prediction

**BITS Pilani WILP | M.Sc. (Data Science and AI) | Machine Learning Model Engineering — Graded Assignment 1**  
**Author:** Gundelli Poojith (`2025EM1200084`)

An end-to-end, leak-free production machine learning system for imbalanced telecom subscriber churn prediction (**Option A**), featuring deterministic row-wise domain engineering, stratified train/validation/test partitioning, cost-sensitive LightGBM modeling with business-cost threshold optimization, dual serialization (`joblib` + `ONNX`), a FastAPI REST serving layer with Pydantic validation & heuristic fallback, a vectorized Batch CLI scorer, PSI/KS/Chi-Square drift monitoring, and empirical latency/throughput profiling.

---

## Repository Structure

```text
mini-production-ml-system/
├── README.md
├── requirements.txt                # Pinned Python 3.11 dependencies
├── pyproject.toml                  # Pytest pythonpath configuration
├── Dockerfile                      # Optional production container image
├── .github/workflows/ci.yml        # Automated CI data, training & test gates
├── configs/
│   └── config.yaml                 # Data splits, business cost matrix, SLAs & drift thresholds
├── data/
│   ├── raw/                        # IBM Telco Customer Churn dataset (7,043 rows)
│   └── processed/                  # Stratified train/val/test splits + unseen batch sample
├── artifacts/
│   ├── churn_model_bundle.joblib   # Champion pipeline + fallback heuristic + ref stats
│   ├── churn_model.onnx            # Portable ONNX Runtime pipeline (float32)
│   ├── leakage_audit.json          # Disjoint ID & train-only preprocessor proof
│   ├── evaluation_report.json      # Held-out test metrics & ablation results
│   ├── model_card_metadata.json    # Hyperparameters & ONNX parity diagnostics
│   ├── benchmark_results.json      # Empirical p50/p95/p99 latency, RPS & edge-case checks
│   ├── drift_report.json           # Multi-regime PSI / KS / Chi-Square drift simulation
│   └── plots/                      # High-DPI evaluation, profiling & drift charts
├── src/
│   ├── features.py                 # Shared row-wise feature engineering & ColumnTransformer
│   ├── models.py                   # Interpretable HeuristicChurnRule (baseline & fallback)
│   ├── data_pipeline.py            # Ingestion, SHA-256 verification, leak-free splitting
│   ├── train.py                    # Multi-model training, cost thresholding, Joblib/ONNX export
│   ├── evaluate.py                 # Test evaluation, calibration, feature importance & plots
│   ├── monitoring.py               # PSI, KS-test, Chi-Square & retraining trigger simulation
│   └── serving/
│       ├── schemas.py              # Pydantic v2 input/output contracts & validators
│       ├── predictor.py            # Decoupled inference engine + 3-tier fallback logic
│       ├── app.py                  # FastAPI REST service (/health, /predict, /predict/batch, /metrics)
│       ├── predict_batch.py        # Production vectorized batch scoring CLI
│       └── benchmark.py            # Live Uvicorn HTTP + batch profiling & 8 edge-case tests
└── tests/
    ├── test_pipeline_leakage.py
    ├── test_schemas_and_api.py
    └── test_batch_and_drift.py
```

---

## Quickstart & Reproducible Execution

### 1. Environment Setup (Python 3.11)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the End-to-End Offline ML Lifecycle
```bash
# Phase 1: Ingest raw dataset, create stratified 70/15/15 splits & run leakage audit
python -m src.data_pipeline

# Phase 2: Train baselines & cost-sensitive models, tune threshold on Val, export Joblib + ONNX
python -m src.train

# Phase 2 (Eval): Evaluate all candidates on untouched Test set & generate plots
python -m src.evaluate

# Phase 4 (Drift): Run 3-regime PSI / KS / Chi-Square drift & retraining trigger simulation
python -m src.monitoring
```

### 3. Online REST Serving (FastAPI)
Start the API server:
```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

Health & Prometheus metrics checks:
```bash
curl -s http://127.0.0.1:8000/health | python -m json.tool
curl -s http://127.0.0.1:8000/metrics
```

Single subscriber prediction (`joblib` or `onnx` backend):
```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "backend": "onnx",
    "subscriber": {
      "customerID": "DEMO-0001",
      "gender": "Female",
      "SeniorCitizen": 0,
      "Partner": "No",
      "Dependents": "No",
      "tenure": 3,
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
      "MonthlyCharges": 94.5,
      "TotalCharges": 283.5
    }
  }' | python -m json.tool
```

Test graceful degradation when primary model scoring fails:
```bash
curl -s -X POST "http://127.0.0.1:8000/predict?simulate_failure=true" \
  -H "Content-Type: application/json" \
  -d '{ "subscriber": { "customerID": "FALLBACK-1", "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 75.0, "TotalCharges": " " } }'
```

### 4. Vectorized Batch Scoring CLI
```bash
python -m src.serving.predict_batch \
  --input data/processed/sample_batch_unseen.csv \
  --output artifacts/batch_predictions.csv \
  --backend joblib
```

### 5. Empirical Benchmarking & Unit Tests
```bash
# Run live Uvicorn HTTP profiling (500 seq + 500 concurrent), batch scaling & 8 edge-case tests
python -m src.serving.benchmark

# Run full pytest suite
pytest tests/ -v
```

### 6. Optional Docker Execution
```bash
docker build -t telco-churn-api:1.0.0 .
docker run --rm -p 8000:8000 telco-churn-api:1.0.0
```
