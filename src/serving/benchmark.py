"""Phase 4: Empirical latency, concurrency, batch throughput & edge-case robustness benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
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

_CLIENT_LOAD_SCRIPT = """
import json
import sys
import time
import httpx2 as httpx

bases = sys.argv[1].split(",")
backend = sys.argv[2]
n_reqs = int(sys.argv[3])
start_at = float(sys.argv[4])
client_id = int(sys.argv[5])

with open(sys.argv[6], "r", encoding="utf-8") as _f:
    recs = json.load(_f)
client = httpx.Client(base_url=bases[client_id % len(bases)], timeout=15.0)
try:
    client.post("/predict", json={"subscriber": recs[client_id % len(recs)], "backend": backend}).raise_for_status()
    while time.time() < start_at:
        time.sleep(0.002)
    t_start = time.perf_counter()
    lats = []
    for i in range(n_reqs):
        t0 = time.perf_counter()
        client.post("/predict", json={"subscriber": recs[(client_id * 13 + i) % len(recs)], "backend": backend}).raise_for_status()
        lats.append((time.perf_counter() - t0) * 1000.0)
    elapsed = time.perf_counter() - t_start
finally:
    client.close()

print(json.dumps({"lats": lats, "elapsed": elapsed}))
"""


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


def _benchmark_instance_scaling(
    n_instances: int,
    payload_pool: list[dict[str, Any]],
    n_clients: int = 8,
    reqs_per_client: int = 63,
) -> dict[str, dict[str, float]]:
    """Measure 8-client concurrent HTTP performance across 1, 2, or 4 independent single-worker Uvicorn server instances (client-side modulo distribution across ports)."""
    procs: list[subprocess.Popen[bytes]] = []
    bases: list[str] = []
    for _ in range(n_instances):
        port = find_free_port()
        bases.append(f"http://127.0.0.1:{port}")
        procs.append(
            subprocess.Popen(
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
        )

    out: dict[str, dict[str, float]] = {}
    try:
        for base_url in bases:
            with httpx.Client(base_url=base_url, timeout=10.0) as c0:
                for _ in range(60):
                    try:
                        if c0.get("/health").status_code == 200:
                            break
                    except httpx.RequestError:
                        pass
                    time.sleep(0.15)
                else:
                    raise RuntimeError(f"Server instance at {base_url} failed to become healthy")
                for i in range(10):
                    b_name = "joblib" if i % 2 == 0 else "onnx"
                    c0.post("/predict", json={"subscriber": payload_pool[i % len(payload_pool)], "backend": b_name}).raise_for_status()

        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=True) as tf:
            json.dump(payload_pool[:100], tf)
            tf.flush()
            for backend in ("joblib", "onnx"):
                start_at = time.time() + 1.0
                children = [
                    subprocess.Popen(
                        [sys.executable, "-c", _CLIENT_LOAD_SCRIPT, ",".join(bases), backend, str(reqs_per_client), str(start_at), str(cid), tf.name],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                    for cid in range(n_clients)
                ]
                all_lats: list[float] = []
                max_elapsed = 0.0
                for ch in children:
                    stdout_b, stderr_b = ch.communicate(timeout=30)
                    if ch.returncode != 0:
                        raise RuntimeError(f"Client process failed ({backend}): {stderr_b.decode('utf-8', 'ignore')}")
                    parsed = json.loads(stdout_b.decode("utf-8"))
                    all_lats.extend(parsed["lats"])
                    max_elapsed = max(max_elapsed, float(parsed["elapsed"]))
                out[backend] = summarize_latencies(all_lats, max_elapsed)
    finally:
        for pr in procs:
            pr.terminate()
            try:
                pr.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pr.kill()
                pr.wait(timeout=5)
    return out


def render_benchmark_plot(results: dict[str, Any], cfg: dict[str, Any], perf_plot_path: Path) -> None:
    """Render side-by-side HTTP p95 instance scaling and in-memory batch throughput charts."""
    seq_results = results["sequential_http_500"]
    instance_scaling = results["instance_scaling_8_clients"]
    batch_throughput = results["batch_throughput"]
    batch_sizes = [r["rows"] for r in batch_throughput["onnx"]]

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#334155", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    stage_labels = ["Seq\n(1c / 1 inst)", "8c /\n1 Instance", "8c /\n2 Instances", "8c /\n4 Instances"]
    x = np.arange(len(stage_labels))
    w = 0.34
    jb_p95 = [
        seq_results["joblib"]["p95_ms"],
        instance_scaling["1_instance"]["joblib"]["p95_ms"],
        instance_scaling["2_instances"]["joblib"]["p95_ms"],
        instance_scaling["4_instances"]["joblib"]["p95_ms"],
    ]
    ox_p95 = [
        seq_results["onnx"]["p95_ms"],
        instance_scaling["1_instance"]["onnx"]["p95_ms"],
        instance_scaling["2_instances"]["onnx"]["p95_ms"],
        instance_scaling["4_instances"]["onnx"]["p95_ms"],
    ]
    max_lat = max(jb_p95 + ox_p95)
    sla_p95 = float(cfg["slas"]["online_p95_latency_ms"])
    l_bars1 = axes[0].bar(x - w / 2, jb_p95, width=w, color="#1d4ed8", label="Joblib Pipeline (p95)", alpha=0.9, zorder=3)
    l_bars2 = axes[0].bar(x + w / 2, ox_p95, width=w, color="#0d9488", label="ONNX Runtime (p95)", alpha=0.9, zorder=3)
    axes[0].axhline(sla_p95, color="#991b1b", linestyle="--", linewidth=1.3, label="Online p95 SLA (25 ms)", zorder=2)
    for b in list(l_bars1) + list(l_bars2):
        h = b.get_height()
        y_txt = 26.8 if 20.5 <= h < 25.0 else h + max_lat * 0.02
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            y_txt,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.90),
            zorder=5,
        )
    axes[0].set_ylim(0, max_lat * 1.18)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stage_labels)
    axes[0].set_ylabel("HTTP /predict p95 Latency (ms)")
    axes[0].set_title("Online p95 Latency Across Concurrency & Instance Count", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=7.6)

    xb = np.arange(len(batch_sizes))
    wb = 0.34
    jb_rps = [r["records_per_sec"] for r in batch_throughput["joblib"]]
    ox_rps = [r["records_per_sec"] for r in batch_throughput["onnx"]]
    max_rps = max(jb_rps + ox_rps)
    b1 = axes[1].bar(xb - wb / 2, jb_rps, width=wb, color="#1d4ed8", label="Joblib Pipeline", alpha=0.9, zorder=3)
    b2 = axes[1].bar(xb + wb / 2, ox_rps, width=wb, color="#0f766e", label="ONNX Runtime", alpha=0.9, zorder=3)
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + max_rps * 0.025, f"{h:,.0f}", ha="center", va="bottom", fontsize=7.5, zorder=5)
    axes[1].axhline(float(cfg["slas"]["min_batch_throughput_rps"]), color="#991b1b", linestyle="--", linewidth=1.3, label="Min Batch SLA (5k rec/s)", zorder=2)
    axes[1].set_ylim(0, max_rps * 1.28)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([f"{n:,} rows" for n in batch_sizes])
    axes[1].set_ylabel("Throughput (records / sec)")
    axes[1].set_title("Vectorized Batch Engine Throughput (In-Memory)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="upper left", fontsize=7.6, ncol=2)

    plt.tight_layout()
    plt.savefig(perf_plot_path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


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

            # 2. 8-Scenario Robustness & Edge-Case Verification Suite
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

    # 3. Horizontal Instance Concurrency Scaling (8 independent client processes across 1, 2, 4 single-worker Uvicorn instances)
    instance_scaling = {
        "1_instance": _benchmark_instance_scaling(1, payload_pool),
        "2_instances": _benchmark_instance_scaling(2, payload_pool),
        "4_instances": _benchmark_instance_scaling(4, payload_pool),
    }
    conc_results = instance_scaling["1_instance"]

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

    results = {
        "sequential_http_500": seq_results,
        "concurrent_8_http_500": conc_results,
        "instance_scaling_8_clients": instance_scaling,
        "direct_inprocess_p50_ms": direct_single,
        "batch_throughput": batch_throughput,
        "edge_cases": edge_case_results,
        "prometheus_sample_present": "churn_requests_total" in metrics_text,
    }
    perf_plot_path = plots_dir / "latency_and_throughput_profile.png"
    render_benchmark_plot(results, cfg, perf_plot_path)
    Path(cfg["artifacts"]["benchmark_results_path"]).write_text(json.dumps(results, indent=2), encoding="utf-8")

    ox_rps = [r["records_per_sec"] for r in batch_throughput["onnx"]]

    print(
        f"Benchmark complete | Seq ONNX p95={seq_results['onnx']['p95_ms']}ms | "
        f"Conc(8c) ONNX p95: 1i={instance_scaling['1_instance']['onnx']['p95_ms']}ms, "
        f"2i={instance_scaling['2_instances']['onnx']['p95_ms']}ms, "
        f"4i={instance_scaling['4_instances']['onnx']['p95_ms']}ms | "
        f"Batch 50k ONNX={ox_rps[-1]:,.0f} rec/s | "
        f"Edge cases passed={sum(e['passed'] for e in edge_case_results)}/{len(edge_case_results)}"
    )
    return results


if __name__ == "__main__":
    run_benchmark()
