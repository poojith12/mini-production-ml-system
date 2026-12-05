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
│   ├── raw/                        # IBM Telco Customer Churn CSV (7,043 rows, IBM telco-customer-churn-on-icp4d)
│   └── processed/                  # Stratified train/val/test splits + unseen batch sample
├── artifacts/
│   ├── churn_model_bundle.joblib   # Production Champion bundle + fallback + ref stats (208.7 KB)
│   ├── training_candidates.joblib  # Offline candidate pipelines & validation archive for evaluate.py
│   ├── churn_model.onnx            # Portable ONNX Runtime pipeline (106.1 KB, float32)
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
│       ├── predictor.py            # Decoupled inference engine, risk tiers & heuristic fallback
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

# Phase 4 (Drift): Run 3-regime & 6-window rolling PSI / KS / Chi-Square drift simulation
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
  -d '{ "subscriber": { "customerID": "FALLBACK-1", "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 75.0, "TotalCharges": " " } }' | python -m json.tool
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
# Run live Uvicorn HTTP profiling (seq + 1/2/4-instance 8-client scaling), batch & 8 edge-case tests
python -m src.serving.benchmark

# Run full pytest suite
pytest tests/ -v
```

### 6. Optional Docker Execution
```bash
docker build -t telco-churn-api:1.0.0 .
docker run --rm -p 8000:8000 telco-churn-api:1.0.0
```

---

## Empirical Results & Architecture Summary

- **Consistent Feature Transformations (`src/features.py`):** Shared row-wise domain engineering module ensures identical feature transformations across training, evaluation, batch CLI scoring, and online FastAPI inference.
- **Champion Model (`LGBMClassifier`, Locked on Validation PR-AUC = `0.6445`, Cutoff = `0.55`):** Configured with `n_estimators=220, learning_rate=0.04, max_depth=3, num_leaves=7, min_child_samples=60, colsample_bytree=0.85, reg_lambda=2.0, scale_pos_weight=2.7691, random_state=42` (selected on Validation over `(max_depth, num_leaves, min_child_samples) in {(3,7,40), (3,7,60), (4,12,50), (4,15,35)}`). No post-hoc probability calibration (Platt or isotonic) is applied to the cost-weighted boost scores; instead, operating cutoff `0.55` is selected directly on Validation expected net savings, whereas theoretical Bayes cutoff `0.3125` (derived under a calibrated-posterior assumption) is applied as an unshifted-scale approximation on the smoothed empirical churn-risk estimates of `HeuristicChurnRule` during fallback.
  - Held-Out Test (`n = 1,057`, evaluated once with zero influence on selection): **PR-AUC = `0.6648`**, **ROC-AUC = `0.8377`**, **F1-Macro = `0.7330`**, **Recall@P60 = `0.6050`**, **Brier = `0.1624`**.
  - **Simulated Retention Value (`$14,500` / `$13,718 per 1k`):** Computed under an illustrative unit-economics model (`V_LTV = $400`, `C_offer = $50`, `η = 0.40` assumed save rate) vs. passive no-intervention (`$0`), treat-all (`-$7,890`), and unweighted LightGBM @ `0.50` (`$11,060`).
- **ONNX Validation Parity (`n = 1,056`):** `p99 |Δp| = 9.01e-08`, `mean |Δp| = 1.06e-04`, isolated `float32` split-boundary `max |Δp| = 0.1068`, and **100.00% binary decision agreement (`1,056/1,056`)** at cutoff `0.55`.
- **Empirical Serving Benchmarks (Persistent Keep-Alive Clients, Direct In-Process `p50 = 4.11 ms` ONNX / `7.31 ms` Joblib):**
  - **Sequential HTTP (500 reqs, 1 single-worker instance):** ONNX `p50 = 5.30 ms, p95 = 5.86 ms, p99 = 8.07 ms` (`183.4 req/s`) vs. Joblib `p50 = 8.80 ms, p95 = 9.16 ms, p99 = 9.38 ms` (`112.9 req/s`), well below the `25 ms` `p95` SLA.
  - **Horizontal Multi-Instance 8-Client Concurrency Scaling (504 reqs across 8 client processes distributed via client-side modulo port assignment across 1, 2, and 4 independent single-worker Uvicorn instances; no external load balancer in the local benchmark):**
    - `1 Instance`: ONNX `p95 = 76.58 ms` (`174.8 req/s`, Little's Law `L = λW = 7.91`); Joblib `p95 = 100.43 ms` (`115.7 req/s`) -> observed per-process resource contention and queueing exceeds the `25 ms` `p95` SLA.
    - `2 Instances`: ONNX `p95 = 28.91 ms` (`352.1 req/s`, `L = 7.89`); Joblib `p95 = 44.55 ms` (`219.0 req/s`).
    - `4 Instances`: ONNX **`p95 = 21.14 ms`** (`p99 = 49.42 ms`, **`538.9 req/s`**, `3.08x` over 1 instance); Joblib **`p95 = 24.47 ms`** (`367.5 req/s`) -> **both backends satisfy the `< 25 ms` `p95` SLA at 8-client load** (`p99` is reported transparently as tail latency; scaling across independent OS processes relieves per-process contention and queueing; this black-box HTTP benchmark does not isolate the exact internal bottleneck).
  - **Vectorized 50k Batch Engine Scoring (`predict_dataframe` in-memory, 3-Run Median):** `19,806 rec/s` (ONNX) / `19,170 rec/s` (Joblib) vs. `>5,000 rec/s` SLA.
- **Fallback & Simulated Drift Regimes + Rolling Stream:**
  - `HeuristicChurnRule` (smoothed empirical churn-risk estimator using `m`-estimated bucket frequencies, without separate post-hoc probability calibration) activates reliably on primary failure using theoretical economic cutoff `0.3125` as an unshifted-scale approximation (distinct from the cost-weighted `0.55` score scale).
  - `src/monitoring.py` verifies both the 3 controlled regimes (`NOMINAL` -> `WARNING` [`BillDiff PSI = 0.2481`] -> `CRITICAL_RETRAIN` [`Pred PSI = 1.3523`]) and a 6-window simulated rolling stream (`W1`–`W6`, `n = 250`/window): progressive escalation `NOMINAL` (`W1`–`W2`) -> `WARNING` (`W3` `0.1691`, `W4` `0.5100`) -> `CRITICAL_RETRAIN` (`W5`–`W6`, plus simulated delayed-label PR-AUC drop `-0.2746` at `W6`).
- **Methodological Scope & Limitations:**
  - Single deterministic `70/15/15` stratified split (`random_state = 42`) without repeated k-fold cross-validation or bootstrap confidence intervals around test metrics (`n = 1,057`); neither candidate classifiers nor `HeuristicChurnRule` undergo formal post-hoc probability calibration (Platt or isotonic scaling).
  - Dollar savings reflect simulated expected value under assumed intervention efficacy (`0.40`) rather than randomized A/B uplift measurements, and the cross-sectional snapshot lacks event timestamps (production warehouse pipelines must enforce point-in-time joins).
  - Local single-host multi-instance benchmarks distribute `8` persistent clients via client-side modulo port assignment (`client_id % n_instances`) across independent single-worker Uvicorn processes rather than a reverse proxy, L7 load balancer, or multi-node container cluster.
  - Controlled drift regimes, 6-window rolling stream (`W1` to `W6`), and 30-day realized PR-AUC degradation are deterministic offline simulations; live streaming collectors, automated retraining execution, and canary promotion are scoped as proposed architecture extensions.
