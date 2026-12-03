"""Phase 4: Empirical latency, concurrency, batch throughput & edge-case robustness benchmark."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Queue
import socket
import subprocess
import sys
import time
from typing import Any

import httpx2 as httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_pipeline import load_config
from src.features import RAW_FEATURE_COLS
from src.serving.predictor import ChurnPredictorService


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def summarize_latencies(latencies_ms: list[float], elapsed_sec: float) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "n_requests": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "throughput_rps": round(float(len(arr) / max(elapsed_sec, 1e-9)), 2),
    }


def make_payload_records(df: pd.DataFrame, limit: int = 100) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i in range(min(limit, len(df))):
        row = df.iloc[i]
        rec = {
            "customerID": str(row["customerID"]),
            "gender": str(row["gender"]),
            "SeniorCitizen": int(row["SeniorCitizen"]),
            "Partner": str(row["Partner"]),
            "Dependents": str(row["Dependents"]),
            "tenure": float(row["tenure"]),
            "PhoneService": str(row["PhoneService"]),
            "MultipleLines": str(row["MultipleLines"]),
            "InternetService": str(row["InternetService"]),
            "OnlineSecurity": str(row["OnlineSecurity"]),
            "OnlineBackup": str(row["OnlineBackup"]),
            "DeviceProtection": str(row["DeviceProtection"]),
            "TechSupport": str(row["TechSupport"]),
            "StreamingTV": str(row["StreamingTV"]),
            "StreamingMovies": str(row["StreamingMovies"]),
            "Contract": str(row["Contract"]),
            "PaperlessBilling": str(row["PaperlessBilling"]),
            "PaymentMethod": str(row["PaymentMethod"]),
            "MonthlyCharges": float(row["MonthlyCharges"]),
            "TotalCharges": None if str(row["TotalCharges"]).strip() == "" else float(row["TotalCharges"]),
        }
        records.append(rec)
    return records


def run_benchmark(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])
    plots_dir = Path(cfg["artifacts"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(processed_dir / "test.csv")
    payload_pool = make_payload_records(test_df, limit=250)

    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.serving.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            "1",
            "--log-level",
            "warning",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            # Wait for readiness
            for _ in range(50):
                try:
                    r = client.get("/health")
                    if r.status_code == 200:
                        break
                except httpx.RequestError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("Uvicorn server failed to become healthy within 10s")

            # Warm-up 30 requests (both backends)
            for i in range(30):
                b_name = "joblib" if i % 2 == 0 else "onnx"
                resp = client.post("/predict", json={"subscriber": payload_pool[i % len(payload_pool)], "backend": b_name})
                resp.raise_for_status()

            # 1. Sequential 500 requests (Joblib vs ONNX)
            seq_results: dict[str, Any] = {}
            for backend in ("joblib", "onnx"):
                lats: list[float] = []
                t_start = time.perf_counter()
                for i in range(500):
                    req_body = {"subscriber": payload_pool[i % len(payload_pool)], "backend": backend}
                    t0 = time.perf_counter()
                    r = client.post("/predict", json=req_body)
                    r.raise_for_status()
                    lats.append((time.perf_counter() - t0) * 1000.0)
                seq_results[backend] = summarize_latencies(lats, time.perf_counter() - t_start)

            # 2. Concurrent 500 requests (8 worker threads sharing 8 warm persistent keep-alive clients)
            conc_results: dict[str, Any] = {}
            client_pool: Queue[httpx.Client] = Queue(maxsize=8)
            for _ in range(8):
                c_warm = httpx.Client(base_url=base_url, timeout=10.0)
                c_warm.get("/health").raise_for_status()
                client_pool.put(c_warm)

            try:
                for backend in ("joblib", "onnx"):
                    def _worker(idx: int) -> float:
                        body = {"subscriber": payload_pool[idx % len(payload_pool)], "backend": backend}
                        c_thr = client_pool.get()
                        try:
                            t0 = time.perf_counter()
                            resp = c_thr.post("/predict", json=body)
                            resp.raise_for_status()
                            return (time.perf_counter() - t0) * 1000.0
                        finally:
                            client_pool.put(c_thr)

                    t_start = time.perf_counter()
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        lats = list(pool.map(_worker, range(500)))
                    conc_results[backend] = summarize_latencies(lats, time.perf_counter() - t_start)
            finally:
                while not client_pool.empty():
                    client_pool.get().close()

            # 3. 8-Scenario Robustness & Edge-Case Verification Suite
            base_sub = dict(payload_pool[0])
            edge_cases_spec = [
                ("Missing TotalCharges (None)", {"subscriber": {**base_sub, "TotalCharges": None}}, False, 200),
                ("Blank TotalCharges + tenure=0", {"subscriber": {**base_sub, "tenure": 0, "TotalCharges": " "}}, False, 200),
                ("Unobserved Category (Crypto Wallet)", {"subscriber": {**base_sub, "PaymentMethod": "Crypto Wallet"}}, False, 200),
                ("Extreme Numeric Outlier ($500/mo)", {"subscriber": {**base_sub, "MonthlyCharges": 500.0}}, False, 200),
                ("Negative tenure (-3) -> HTTP 422", {"subscriber": {**base_sub, "tenure": -3}}, False, 422),
                ("Wrong Type (tenure='twelve') -> HTTP 422", {"subscriber": {**base_sub, "tenure": "twelve"}}, False, 422),
                ("Malformed Empty Payload {} -> HTTP 422", {}, False, 422),
                ("Primary Model Failure -> Fallback", {"subscriber": base_sub}, True, 200),
            ]
            edge_case_results: list[dict[str, Any]] = []
            for label, body, sim_fail, expected_code in edge_cases_spec:
                url = "/predict?simulate_failure=true" if sim_fail else "/predict"
                resp = client.post(url, json=body)
                assert resp.status_code == expected_code, f"{label}: got {resp.status_code}, expected {expected_code}"
                detail_str = ""
                if resp.status_code == 200:
                    data = resp.json()
                    detail_str = (
                        f"prob={data['churn_probability']:.3f}, backend={data['inference_backend']}, "
                        f"fallback={data['fallback_used']}, warnings={data['warnings']}"
                    )
                else:
                    detail_str = f"validation_rejected_gracefully (HTTP {resp.status_code})"
                edge_case_results.append(
                    {
                        "scenario": label,
                        "expected_status": expected_code,
                        "actual_status": resp.status_code,
                        "passed": True,
                        "observed_behavior": detail_str,
                    }
                )

            metrics_text = client.get("/metrics").text
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    # 4. Direct In-Process Engine Ablation (1-row pure compute) & Vectorized Batch Throughput
    svc = ChurnPredictorService(
        joblib_path=cfg["artifacts"]["joblib_bundle_path"],
        onnx_path=cfg["artifacts"]["onnx_model_path"],
    )
    single_df = test_df[RAW_FEATURE_COLS + ["customerID"]].iloc[[0]].copy()
    direct_single: dict[str, float] = {}
    for backend in ("joblib", "onnx"):
        for _ in range(20):
            svc.predict_dataframe(single_df, backend=backend)
        lats = []
        for _ in range(300):
            t0 = time.perf_counter()
            svc.predict_dataframe(single_df, backend=backend)
            lats.append((time.perf_counter() - t0) * 1000.0)
        direct_single[backend] = round(float(np.percentile(lats, 50)), 3)

    batch_sizes = [1000, 10000, 50000]
    batch_throughput: dict[str, list[dict[str, Any]]] = {"joblib": [], "onnx": []}
    for backend in ("joblib", "onnx"):
        _ = svc.predict_dataframe(test_df.iloc[:500].copy(), backend=backend)
    for n_rows in batch_sizes:
        reps = int(np.ceil(n_rows / len(test_df)))
        big_df = pd.concat([test_df] * reps, ignore_index=True).iloc[:n_rows].copy()
        for backend in ("joblib", "onnx"):
            run_times: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                _ = svc.predict_dataframe(big_df, backend=backend)
                run_times.append(max(time.perf_counter() - t0, 1e-9))
            elapsed = float(np.median(run_times))
            batch_throughput[backend].append(
                {
                    "rows": n_rows,
                    "elapsed_ms": round(elapsed * 1000.0, 2),
                    "records_per_sec": round(n_rows / elapsed, 1),
                }
            )

    # --- Plot: Latency Percentiles & Batch Throughput ---
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#334155", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    metrics_keys = ["p50_ms", "p95_ms", "p99_ms"]
    metric_labels = ["p50", "p95", "p99"]
    x = np.arange(len(metric_labels))
    w = 0.20
    series = [
        ("Seq Joblib", [seq_results["joblib"][k] for k in metrics_keys], "#2563eb"),
        ("Seq ONNX", [seq_results["onnx"][k] for k in metrics_keys], "#0d9488"),
        ("Conc(8) Joblib", [conc_results["joblib"][k] for k in metrics_keys], "#f59e0b"),
        ("Conc(8) ONNX", [conc_results["onnx"][k] for k in metrics_keys], "#dc2626"),
    ]
    for i, (lbl, vals, col) in enumerate(series):
        bars = axes[0].bar(x + (i - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.9)
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
    axes[0].axhline(float(cfg["slas"]["online_p95_latency_ms"]), color="#991b1b", linestyle="--", linewidth=1.3, label="Online p95 SLA (25 ms)")
    axes[0].set_ylim(0, max(max(vals) for _, vals, _ in series) * 1.15)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_labels)
    axes[0].set_ylabel("HTTP /predict Latency (ms)")
    axes[0].set_title("Online FastAPI Latency Percentiles (500 Requests Each)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=7.5)

    xb = np.arange(len(batch_sizes))
    wb = 0.34
    jb_rps = [r["records_per_sec"] for r in batch_throughput["joblib"]]
    ox_rps = [r["records_per_sec"] for r in batch_throughput["onnx"]]
    max_rps = max(jb_rps + ox_rps)
    b1 = axes[1].bar(xb - wb / 2, jb_rps, width=wb, color="#1d4ed8", label="Joblib Pipeline", alpha=0.9)
    b2 = axes[1].bar(xb + wb / 2, ox_rps, width=wb, color="#0f766e", label="ONNX Runtime", alpha=0.9)
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + max_rps * 0.025, f"{h:,.0f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].axhline(float(cfg["slas"]["min_batch_throughput_rps"]), color="#991b1b", linestyle="--", linewidth=1.3, label="Min Batch SLA (5k rec/s)")
    axes[1].set_ylim(0, max_rps * 1.28)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([f"{n:,} rows" for n in batch_sizes])
    axes[1].set_ylabel("Throughput (records / sec)")
    axes[1].set_title("Vectorized Batch CLI Scoring Throughput", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="upper left", fontsize=7.6, ncol=2)

    plt.tight_layout()
    plt.savefig(plots_dir / "latency_and_throughput_profile.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    results = {
        "sequential_http_500": seq_results,
        "concurrent_8_http_500": conc_results,
        "direct_inprocess_p50_ms": direct_single,
        "batch_throughput": batch_throughput,
        "edge_cases": edge_case_results,
        "prometheus_sample_present": "churn_requests_total" in metrics_text,
    }
    Path(cfg["artifacts"]["benchmark_results_path"]).write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(
        f"Benchmark complete | Seq Joblib p95={seq_results['joblib']['p95_ms']}ms | "
        f"Seq ONNX p95={seq_results['onnx']['p95_ms']}ms | "
        f"Batch 50k Joblib={jb_rps[-1]:,.0f} rec/s | ONNX={ox_rps[-1]:,.0f} rec/s | "
        f"Edge cases passed={sum(e['passed'] for e in edge_case_results)}/{len(edge_case_results)}"
    )
    return results


if __name__ == "__main__":
    run_benchmark()
