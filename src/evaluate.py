"""Phase 2: Held-out Test evaluation, imbalance ablation, calibration & publication plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.data_pipeline import load_config
from src.features import TARGET_COL, engineer_domain_features, strip_png_metadata
from src.train import compute_retention_savings, get_assumed_save_rate, score_split


def run_evaluation(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    cost_cfg = cfg["business_cost"]
    processed_dir = Path(cfg["data"]["processed_dir"])
    plots_dir = Path(cfg["artifacts"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = Path(cfg["artifacts"]["joblib_bundle_path"])
    bundle = joblib.load(bundle_path)
    candidates_path = bundle_path.parent / "training_candidates.joblib"
    eval_archive = joblib.load(candidates_path) if candidates_path.exists() else bundle
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    X_val = engineer_domain_features(val_df)
    y_val = val_df[TARGET_COL].to_numpy(dtype=int)
    X_test = engineer_domain_features(test_df)
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    candidates: dict[str, Any] = eval_archive["candidate_models"]
    val_summary: dict[str, Any] = eval_archive["val_summary"]
    champion_name: str = bundle["champion_name"]
    champion_thr: float = float(bundle["optimal_threshold"])

    # Evaluate every candidate once on untouched Test split
    test_results: dict[str, Any] = {}
    test_probs_map: dict[str, np.ndarray] = {}

    for name, est in candidates.items():
        probs = est.predict_proba(X_test)[:, 1]
        test_probs_map[name] = probs
        val_opt_thr = float(val_summary[name]["val_optimal_threshold"])
        test_results[name] = {
            "at_0_50": score_split(y_test, probs, 0.50, cost_cfg),
            "at_val_optimal": score_split(y_test, probs, val_opt_thr, cost_cfg),
            "val_optimal_threshold": val_opt_thr,
        }

    # Passive "do nothing" baseline and "treat everyone" baseline on Test
    n_test = len(y_test)
    n_pos_test = int(np.sum(y_test == 1))
    n_neg_test = int(np.sum(y_test == 0))
    save_rate = get_assumed_save_rate(cost_cfg)
    treat_all_savings = (
        n_pos_test
        * (save_rate * float(cost_cfg["ltv_saved_on_retention"]) - float(cost_cfg["retention_offer_cost"]))
        - n_neg_test * float(cost_cfg["retention_offer_cost"])
    )

    # Top feature importances from Champion Pipeline
    champ_pipe = bundle["champion_pipeline"]
    feat_names = champ_pipe.named_steps["prep"].get_feature_names_out()
    clf = champ_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_.astype(float)
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0]).astype(float)
    else:
        importances = np.zeros(len(feat_names))

    top_idx = np.argsort(importances)[::-1][:12]
    top_features = [
        {"feature": str(feat_names[i]).replace("num__", "").replace("cat__", ""), "importance": float(importances[i])}
        for i in top_idx
    ]

    # --- Plot 1: PR Curves & ROC Curves ---
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#334155", "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    display_order = [
        ("dummy_stratified", "Dummy Stratified", "#94a3b8", ":"),
        ("heuristic_rule", "Domain Heuristic Baseline", "#64748b", "--"),
        ("logistic_regression_balanced", "Logistic Reg. (Balanced)", "#2563eb", "-."),
        ("random_forest_balanced", "Random Forest (Balanced)", "#0d9488", "--"),
        ("lightgbm_unweighted", "LightGBM (Unweighted)", "#f59e0b", ":"),
        ("lightgbm_cost_weighted", "LightGBM (Cost-Weighted Champion)", "#dc2626", "-"),
    ]

    prevalence = float(np.mean(y_test))
    axes[0].axhline(prevalence, color="#cbd5e1", linestyle="--", linewidth=1, label=f"No-Skill Prevalence ({prevalence:.3f})")
    axes[1].plot([0, 1], [0, 1], color="#cbd5e1", linestyle="--", linewidth=1, label="Random Chance (0.500)")

    for key, label, color, ls in display_order:
        probs = test_probs_map[key]
        prec, rec, _ = precision_recall_curve(y_test, probs)
        fpr, tpr, _ = roc_curve(y_test, probs)
        pr_auc = test_results[key]["at_0_50"]["pr_auc"]
        roc_auc = test_results[key]["at_0_50"]["roc_auc"]
        lw = 2.2 if key == champion_name else 1.5
        axes[0].plot(rec, prec, color=color, linestyle=ls, linewidth=lw, drawstyle="steps-post", label=f"{label} ({pr_auc:.3f})")
        axes[1].plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} ({roc_auc:.3f})")

    axes[0].set_title("Precision-Recall Curve (Test Set, n=1,057)", fontweight="bold")
    axes[0].set_xlabel("Recall (Churn Class)")
    axes[0].set_ylabel("Precision (Churn Class)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=7.5, frameon=True)

    axes[1].set_title("ROC Curve (Test Set, n=1,057)", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=7.5, frameon=True)

    plt.tight_layout()
    pr_roc_path = plots_dir / "pr_and_roc_curves.png"
    plt.savefig(pr_roc_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    strip_png_metadata(pr_roc_path)

    # --- Plot 2: Business Cost & Threshold Optimization Curve ---
    champ_val_probs = candidates[champion_name].predict_proba(X_val)[:, 1]
    champ_test_probs = test_probs_map[champion_name]
    thresholds = np.linspace(0.05, 0.90, 171)

    val_sav_1k, test_sav_1k, test_prec, test_rec = [], [], [], []
    for t in thresholds:
        vs = compute_retention_savings(
            y_val, (champ_val_probs >= t).astype(int),
            float(cost_cfg["ltv_saved_on_retention"]), float(cost_cfg["retention_offer_cost"]), save_rate
        )
        ts = compute_retention_savings(
            y_test, (champ_test_probs >= t).astype(int),
            float(cost_cfg["ltv_saved_on_retention"]), float(cost_cfg["retention_offer_cost"]), save_rate
        )
        val_sav_1k.append(vs["net_savings_per_1k_usd"])
        test_sav_1k.append(ts["net_savings_per_1k_usd"])
        tp, fp, fn = ts["tp"], ts["fp"], ts["fn"]
        test_prec.append(tp / max(tp + fp, 1))
        test_rec.append(tp / max(tp + fn, 1))

    fig, ax1 = plt.subplots(figsize=(9.5, 4.3), dpi=300)
    ax1.plot(thresholds, val_sav_1k, color="#2563eb", linewidth=2.0, linestyle="--", label="Validation Net Savings ($ / 1k subscribers)")
    ax1.plot(thresholds, test_sav_1k, color="#0f766e", linewidth=2.2, label="Test Net Savings ($ / 1k subscribers)")
    ax1.axvline(champion_thr, color="#dc2626", linestyle="-.", linewidth=1.6, label=f"Selected Val-Optimal Threshold ({champion_thr:.2f})")
    ax1.axvline(0.50, color="#64748b", linestyle=":", linewidth=1.3, label="Naive Default Threshold (0.50)")
    ax1.set_xlabel("Decision Probability Threshold ($\\tau$)")
    ax1.set_ylabel("Expected Net Retention Savings ($ per 1,000 Subscribers)", color="#0f766e", fontweight="bold")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(thresholds, test_prec, color="#d97706", linewidth=1.4, alpha=0.8, label="Test Precision")
    ax2.plot(thresholds, test_rec, color="#7c3aed", linewidth=1.4, alpha=0.8, label="Test Recall")
    ax2.set_ylabel("Precision / Recall", color="#475569")
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7.8, frameon=True)
    plt.title("Business-Cost Threshold Optimization: Net Retention Savings vs. Decision Cutoff", fontweight="bold")
    plt.tight_layout()
    cost_path = plots_dir / "threshold_cost_curve.png"
    plt.savefig(cost_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    strip_png_metadata(cost_path)

    # --- Plot 3: Confusion Matrix & Calibration Curve ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    champ_preds = (champ_test_probs >= champion_thr).astype(int)
    cm = confusion_matrix(y_test, champ_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained (0)", "Churned (1)"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].set_title(f"Champion Confusion Matrix (Test, $\\tau$={champion_thr:.2f})", fontweight="bold")

    for key, label, color in [
        ("logistic_regression_balanced", "Logistic Reg. (Balanced)", "#2563eb"),
        ("lightgbm_unweighted", "LightGBM (Unweighted)", "#f59e0b"),
        ("lightgbm_cost_weighted", "LightGBM (Cost-Weighted)", "#dc2626"),
    ]:
        prob_true, prob_pred = calibration_curve(y_test, test_probs_map[key], n_bins=8, strategy="uniform")
        axes[1].plot(prob_pred, prob_true, marker="o", linewidth=1.8, color=color, label=label)
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect Calibration")
    axes[1].set_title("Reliability / Probability Calibration (Test Set)", fontweight="bold")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Churn Fraction")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    cm_path = plots_dir / "confusion_and_calibration.png"
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    strip_png_metadata(cm_path)

    # --- Plot 4: Top Feature Importances ---
    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=300)
    rev_feats = list(reversed(top_features))
    ax.barh([f["feature"] for f in rev_feats], [f["importance"] for f in rev_feats], color="#1d4ed8", alpha=0.88)
    ax.set_title("Top 12 Churn Feature Importances (LightGBM Split Counts)", fontweight="bold")
    ax.set_xlabel("Split Importance")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    feat_path = plots_dir / "feature_importance.png"
    plt.savefig(feat_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    strip_png_metadata(feat_path)

    report = {
        "champion_name": champion_name,
        "champion_threshold": champion_thr,
        "test_rows": n_test,
        "test_positives": n_pos_test,
        "baselines": {
            "no_intervention_savings_usd": 0.0,
            "treat_all_savings_usd": float(treat_all_savings),
            "treat_all_savings_per_1k_usd": float(treat_all_savings * 1000.0 / n_test),
        },
        "test_results": test_results,
        "top_features": top_features,
    }

    report_path = Path(cfg["artifacts"]["evaluation_report_path"])
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Evaluation complete on Test (n={n_test}): champion={champion_name} "
        f"PR-AUC={test_results[champion_name]['at_val_optimal']['pr_auc']:.4f}, "
        f"F1-Macro={test_results[champion_name]['at_val_optimal']['f1_macro']:.4f}, "
        f"NetSavings=${test_results[champion_name]['at_val_optimal']['net_savings_usd']:.1f}"
    )
    return report


if __name__ == "__main__":
    run_evaluation()
