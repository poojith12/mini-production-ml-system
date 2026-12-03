"""Phase 2: Model training, cost-sensitive imbalance ablation, threshold optimization & ONNX export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from lightgbm import LGBMClassifier
from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes

from src.data_pipeline import load_config
from src.features import (
    MODEL_CATEGORICAL_COLS,
    MODEL_NUMERIC_COLS,
    TARGET_COL,
    build_preprocessor,
    build_training_reference_stats,
    engineer_domain_features,
)
from src.models import HeuristicChurnRule


def register_onnx_converters() -> None:
    """Register LightGBM converter for unified Scikit-Learn Pipeline -> ONNX export."""
    update_registered_converter(
        LGBMClassifier,
        "LightGbmLGBMClassifier",
        calculate_linear_classifier_output_shapes,
        convert_lightgbm,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )


def compute_retention_savings(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ltv_saved: float,
    offer_cost: float,
    save_rate: float,
) -> dict[str, float]:
    """Compute expected net retention savings ($) from confusion matrix outcomes."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    # TP receives offer: save_rate probability of saving ltv_saved minus offer_cost
    # FP receives offer: wastes offer_cost
    # Baseline (no ML / predict all 0): 0 savings, 0 offer cost (relative to passive baseline)
    net_savings = tp * (save_rate * ltv_saved - offer_cost) - fp * offer_cost
    n_total = max(len(y_true), 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "net_savings_usd": float(net_savings),
        "net_savings_per_1k_usd": float(net_savings * 1000.0 / n_total),
    }


def optimize_threshold_on_val(
    y_val: np.ndarray,
    y_prob: np.ndarray,
    ltv_saved: float,
    offer_cost: float,
    save_rate: float,
) -> tuple[float, float]:
    """Find probability threshold maximizing Expected Net Retention Savings on validation."""
    grid = np.linspace(0.05, 0.90, 171)
    best_thresh = 0.50
    best_savings = -np.inf
    for thr in grid:
        preds = (y_prob >= thr).astype(int)
        stats = compute_retention_savings(y_val, preds, ltv_saved, offer_cost, save_rate)
        if stats["net_savings_usd"] > best_savings:
            best_savings = stats["net_savings_usd"]
            best_thresh = float(thr)
    return round(best_thresh, 4), float(best_savings)


def recall_at_precision(y_true: np.ndarray, y_prob: np.ndarray, min_precision: float = 0.60) -> float:
    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    valid = recalls[precisions >= min_precision]
    return float(np.max(valid)) if len(valid) > 0 else 0.0


def get_assumed_save_rate(cost_cfg: dict[str, Any]) -> float:
    """Read assumed campaign save rate (with backward compatibility for legacy bundles)."""
    return float(cost_cfg.get("assumed_save_rate", cost_cfg.get("empirical_save_rate", 0.40)))


def score_split(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_cfg: dict[str, Any],
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    savings = compute_retention_savings(
        y_true,
        y_pred,
        ltv_saved=float(cost_cfg["ltv_saved_on_retention"]),
        offer_cost=float(cost_cfg["retention_offer_cost"]),
        save_rate=get_assumed_save_rate(cost_cfg),
    )
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_churn": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_at_p60": float(recall_at_precision(y_true, y_prob, 0.60)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        **savings,
    }


def export_pipeline_to_onnx(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    threshold: float,
    onnx_path: Path,
) -> dict[str, float]:
    """Export Scikit-Learn Pipeline to ONNX and verify numerical & decision parity."""
    register_onnx_converters()
    initial_types = [(col, FloatTensorType([None, 1])) for col in MODEL_NUMERIC_COLS] + [
        (col, StringTensorType([None, 1])) for col in MODEL_CATEGORICAL_COLS
    ]
    clf = pipeline.named_steps["clf"]
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_types,
        target_opset={"": 15, "ai.onnx.ml": 3},
        options={id(clf): {"zipmap": False}},
    )
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_bytes = onnx_model.SerializeToString()
    onnx_path.write_bytes(onnx_bytes)

    # Verify numerical & decision parity on validation partition
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    feed = {c: X_val[c].to_numpy(dtype=np.float32).reshape(-1, 1) for c in MODEL_NUMERIC_COLS}
    feed.update({c: X_val[c].astype(str).to_numpy().reshape(-1, 1) for c in MODEL_CATEGORICAL_COLS})
    ort_probs = sess.run(None, feed)[1][:, 1]
    sk_probs = pipeline.predict_proba(X_val)[:, 1]
    abs_diff = np.abs(sk_probs - ort_probs)
    max_abs_diff = float(np.max(abs_diff))
    p99_abs_diff = float(np.percentile(abs_diff, 99))
    mean_abs_diff = float(np.mean(abs_diff))
    decision_agreement = float(np.mean((sk_probs >= threshold) == (ort_probs >= threshold)))

    if p99_abs_diff >= 1e-4 or decision_agreement < 0.995:
        raise RuntimeError(
            f"ONNX parity check failed: p99_abs_diff={p99_abs_diff}, agreement={decision_agreement}"
        )
    return {
        "max_abs_diff": max_abs_diff,
        "p99_abs_diff": p99_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "decision_agreement_rate": decision_agreement,
    }


def run_training(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_state"])
    cost_cfg = cfg["business_cost"]
    processed_dir = Path(cfg["data"]["processed_dir"])

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    X_train = engineer_domain_features(train_df)
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    X_val = engineer_domain_features(val_df)
    y_val = val_df[TARGET_COL].to_numpy(dtype=int)

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    pos_weight = float(n_neg / max(n_pos, 1))

    # 1. Dummy Stratified Baseline
    dummy = DummyClassifier(strategy="stratified", random_state=seed)
    dummy.fit(X_train, y_train)

    # 2. Interpretable Domain Heuristic Baseline (also used as production fallback)
    heuristic = HeuristicChurnRule()
    heuristic.fit(X_train, y_train)

    # 3. Logistic Regression (cost-weighted, C tuned on Val PR-AUC)
    best_lr_pipe, best_lr_c, best_lr_prauc = None, 1.0, -1.0
    for c_val in [0.05, 0.2, 0.5, 1.0, 2.0]:
        pipe = Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        prauc = float(average_precision_score(y_val, val_prob))
        if prauc > best_lr_prauc:
            best_lr_prauc = prauc
            best_lr_pipe = pipe
            best_lr_c = c_val

    # 4. Random Forest (cost-weighted subsample, depth-regularized)
    rf_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=10,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)

    # 5. LightGBM: Compare Unweighted vs Cost-Weighted (scale_pos_weight) & Hyperparameter grid
    lgbm_unweighted = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=220,
                    learning_rate=0.04,
                    max_depth=3,
                    num_leaves=7,
                    min_child_samples=40,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=2.0,
                    random_state=seed,
                    n_jobs=1,
                    verbose=-1,
                ),
            ),
        ]
    )
    lgbm_unweighted.fit(X_train, y_train)

    best_lgbm_weighted, best_lgbm_params, best_lgbm_prauc = None, {}, -1.0
    for max_depth, num_leaves, min_child in [(3, 7, 40), (3, 7, 60), (4, 12, 50), (4, 15, 35)]:
        pipe = Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=220,
                        learning_rate=0.04,
                        max_depth=max_depth,
                        num_leaves=num_leaves,
                        min_child_samples=min_child,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        scale_pos_weight=pos_weight,
                        random_state=seed,
                        n_jobs=1,
                        verbose=-1,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        prauc = float(average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1]))
        if prauc > best_lgbm_prauc:
            best_lgbm_prauc = prauc
            best_lgbm_weighted = pipe
            best_lgbm_params = {
                "max_depth": max_depth,
                "num_leaves": num_leaves,
                "min_child_samples": min_child,
                "scale_pos_weight": round(pos_weight, 4),
            }

    # Evaluate all candidates on Validation to choose Champion cleanly without touching Test
    candidates: dict[str, Any] = {
        "dummy_stratified": dummy,
        "heuristic_rule": heuristic,
        "logistic_regression_balanced": best_lr_pipe,
        "random_forest_balanced": rf_pipe,
        "lightgbm_unweighted": lgbm_unweighted,
        "lightgbm_cost_weighted": best_lgbm_weighted,
    }

    val_summary: dict[str, Any] = {}
    for name, est in candidates.items():
        val_prob = est.predict_proba(X_val)[:, 1]
        opt_thr, opt_savings = optimize_threshold_on_val(
            y_val,
            val_prob,
            float(cost_cfg["ltv_saved_on_retention"]),
            float(cost_cfg["retention_offer_cost"]),
            get_assumed_save_rate(cost_cfg),
        )
        val_summary[name] = {
            "at_0_50": score_split(y_val, val_prob, 0.50, cost_cfg),
            "at_val_optimal": score_split(y_val, val_prob, opt_thr, cost_cfg),
            "val_optimal_threshold": opt_thr,
            "val_optimal_savings_usd": opt_savings,
        }

    # Champion selection among production-eligible ML candidates based on Validation PR-AUC
    eligible = ["logistic_regression_balanced", "random_forest_balanced", "lightgbm_unweighted", "lightgbm_cost_weighted"]
    champion_name = max(eligible, key=lambda k: val_summary[k]["at_0_50"]["pr_auc"])
    champion_pipe = candidates[champion_name]
    champion_threshold = float(val_summary[champion_name]["val_optimal_threshold"])

    # Compute training reference stats for drift monitoring (including train predicted probabilities)
    ref_stats = build_training_reference_stats(train_df, X_train, n_bins=10)
    train_probs = champion_pipe.predict_proba(X_train)[:, 1]
    prob_edges = np.linspace(0.0, 1.0, 11)
    prob_counts, _ = np.histogram(train_probs, bins=prob_edges)
    prob_props = np.maximum(prob_counts / max(len(train_probs), 1), 1e-6)
    prob_props = prob_props / prob_props.sum()
    ref_stats["prediction_probability"] = {
        "mean": float(np.mean(train_probs)),
        "std": float(np.std(train_probs)),
        "bin_edges": [float(x) for x in prob_edges],
        "bin_proportions": [float(p) for p in prob_props],
    }

    bayes_threshold = round(
        float(cost_cfg["retention_offer_cost"])
        / (get_assumed_save_rate(cost_cfg) * float(cost_cfg["ltv_saved_on_retention"])),
        4,
    )

    # Decouple lightweight serving bundle (~209 KB) from offline candidate archive
    bundle_path = Path(cfg["artifacts"]["joblib_bundle_path"])
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": cfg["project"]["model_name"],
        "model_version": cfg["project"]["model_version"],
        "champion_name": champion_name,
        "champion_pipeline": champion_pipe,
        "fallback_heuristic": heuristic,
        "optimal_threshold": champion_threshold,
        "fallback_threshold": bayes_threshold,
        "cost_matrix": cost_cfg,
        "training_reference_stats": ref_stats,
    }
    joblib.dump(bundle, bundle_path)

    candidates_path = bundle_path.parent / "training_candidates.joblib"
    joblib.dump(
        {
            "candidate_models": candidates,
            "val_summary": val_summary,
            "champion_name": champion_name,
            "optimal_threshold": champion_threshold,
            "fallback_threshold": bayes_threshold,
        },
        candidates_path,
    )

    # Export Champion to ONNX & verify numerical parity
    onnx_path = Path(cfg["artifacts"]["onnx_model_path"])
    onnx_parity = export_pipeline_to_onnx(champion_pipe, X_val, champion_threshold, onnx_path)

    # Save model card metadata
    model_card = {
        "model_name": cfg["project"]["model_name"],
        "model_version": cfg["project"]["model_version"],
        "champion_name": champion_name,
        "champion_threshold": champion_threshold,
        "fallback_threshold": bayes_threshold,
        "theoretical_bayes_threshold": bayes_threshold,
        "best_hyperparams": {
            "logistic_regression_C": best_lr_c,
            "lightgbm_cost_weighted": best_lgbm_params,
        },
        "joblib_size_kb": round(bundle_path.stat().st_size / 1024.0, 2),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "onnx_validation_parity": onnx_parity,
        "validation_summary": val_summary,
    }
    Path(cfg["artifacts"]["model_card_path"]).write_text(json.dumps(model_card, indent=2), encoding="utf-8")

    print(
        f"Training complete: champion={champion_name}, val_pr_auc={val_summary[champion_name]['at_0_50']['pr_auc']:.4f}, "
        f"opt_thr={champion_threshold:.4f}, onnx_p99_diff={onnx_parity['p99_abs_diff']:.2e}, "
        f"agreement={onnx_parity['decision_agreement_rate']:.4f}"
    )
    return model_card


if __name__ == "__main__":
    run_training()
