"""Production CLI batch scoring script for vectorized subscriber churn scoring."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time

import pandas as pd

from src.features import RAW_FEATURE_COLS
from src.serving.predictor import ChurnPredictorService

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("predict_batch")


def run_batch_scoring(
    input_path: str | Path,
    output_path: str | Path,
    backend: str = "joblib",
    bundle_path: str | Path = "artifacts/churn_model_bundle.joblib",
    onnx_path: str | Path = "artifacts/churn_model.onnx",
) -> dict[str, object]:
    in_file = Path(input_path)
    out_file = Path(output_path)
    if not in_file.exists():
        raise FileNotFoundError(f"Input batch file not found: {in_file}")

    raw_df = pd.read_csv(in_file)
    missing_cols = sorted(set(RAW_FEATURE_COLS) - set(raw_df.columns))
    if missing_cols:
        raise ValueError(f"Input file missing required raw feature columns: {missing_cols}")

    service = ChurnPredictorService(joblib_path=bundle_path, onnx_path=onnx_path)
    t0 = time.perf_counter()
    results = service.predict_dataframe(raw_df, backend=backend)
    elapsed_sec = max(time.perf_counter() - t0, 1e-9)

    out_df = pd.DataFrame(
        [
            {
                "customerID": r["customer_id"],
                "churn_probability": r["churn_probability"],
                "churn_prediction": r["churn_prediction"],
                "risk_tier": r["risk_tier"],
                "recommended_action": r["recommended_action"],
                "inference_backend": r["inference_backend"],
                "fallback_used": r["fallback_used"],
                "warnings": ";".join(r["warnings"]),
            }
            for r in results
        ]
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_file, index=False)

    n_rows = len(out_df)
    n_flagged = int(out_df["churn_prediction"].sum())
    n_warned = int((out_df["warnings"] != "").sum())
    rps = n_rows / elapsed_sec

    summary = {
        "input_file": str(in_file),
        "output_file": str(out_file),
        "rows_scored": n_rows,
        "churn_flagged": n_flagged,
        "churn_rate_predicted": round(n_flagged / max(n_rows, 1), 4),
        "records_with_warnings": n_warned,
        "backend": backend,
        "elapsed_ms": round(elapsed_sec * 1000.0, 2),
        "throughput_records_per_sec": round(rps, 1),
    }
    logger.info("Batch scoring summary: %s", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorized batch churn scoring CLI")
    parser.add_argument("--input", required=True, help="Path to unseen subscriber CSV")
    parser.add_argument("--output", required=True, help="Path to write scored CSV")
    parser.add_argument("--backend", choices=["joblib", "onnx"], default="joblib")
    parser.add_argument("--bundle", default="artifacts/churn_model_bundle.joblib")
    parser.add_argument("--onnx", default="artifacts/churn_model.onnx")
    args = parser.parse_args()

    run_batch_scoring(
        input_path=args.input,
        output_path=args.output,
        backend=args.backend,
        bundle_path=args.bundle,
        onnx_path=args.onnx,
    )


if __name__ == "__main__":
    main()
