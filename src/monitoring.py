"""Phase 4: Operational Drift Monitoring (PSI, KS-Test, Chi-Square) & Retraining Triggers."""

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
from scipy.stats import chisquare, ks_2samp

from src.data_pipeline import load_config
from src.features import MODEL_CATEGORICAL_COLS, MODEL_NUMERIC_COLS, engineer_domain_features


def compute_numeric_psi(
    expected_props: list[float],
    bin_edges: list[float | str],
    actual_values: np.ndarray,
) -> float:
    """Compute Population Stability Index using training quantile bin edges."""
    edges = np.array(
        [-np.inf if x == "-inf" else (np.inf if x == "inf" else float(x)) for x in bin_edges],
        dtype=float,
    )
    clean_actual = actual_values[~np.isnan(actual_values)]
    if len(clean_actual) == 0:
        return 0.0
    counts, _ = np.histogram(clean_actual, bins=edges)
    actual_props = np.maximum(counts / len(clean_actual), 1e-6)
    actual_props = actual_props / actual_props.sum()
    exp_props = np.maximum(np.asarray(expected_props, dtype=float), 1e-6)
    exp_props = exp_props / exp_props.sum()
    return float(np.sum((actual_props - exp_props) * np.log(actual_props / exp_props)))


def compute_categorical_psi_and_chi2(
    ref_proportions: dict[str, float],
    actual_series: pd.Series,
) -> tuple[float, float]:
    """Compute categorical PSI and Chi-Square goodness-of-fit p-value against training reference."""
    n = max(len(actual_series), 1)
    vc = actual_series.astype(str).value_counts(normalize=True)
    all_cats = sorted(set(ref_proportions.keys()) | set(vc.index.tolist()))

    exp_p = np.array([max(ref_proportions.get(c, 1e-6), 1e-6) for c in all_cats], dtype=float)
    exp_p /= exp_p.sum()
    act_p = np.array([max(float(vc.get(c, 1e-6)), 1e-6) for c in all_cats], dtype=float)
    act_p /= act_p.sum()

    psi = float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))

    # Chi-Square on known training categories plus an explicit unseen bucket when novel categories appear
    known_cats = list(ref_proportions.keys())
    s_col = actual_series.astype(str)
    obs_counts = [float((s_col == c).sum()) for c in known_cats]
    exp_counts = [max(ref_proportions[c] * n, 1e-3) for c in known_cats]
    unseen_obs = float((~s_col.isin(known_cats)).sum())
    if unseen_obs > 0.0:
        obs_counts.append(unseen_obs)
        exp_counts.append(1e-3)
    obs_arr = np.array(obs_counts, dtype=float)
    exp_arr = np.array(exp_counts, dtype=float)
    exp_arr = exp_arr * (max(obs_arr.sum(), 1.0) / exp_arr.sum())
    if len(obs_arr) >= 2 and obs_arr.sum() > 0:
        _, p_val = chisquare(f_obs=obs_arr, f_exp=exp_arr)
    else:
        p_val = 1.0
    return psi, float(p_val)


def evaluate_drift_window(
    window_name: str,
    train_eng: pd.DataFrame,
    window_raw: pd.DataFrame,
    bundle: dict[str, Any],
    mon_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate feature drift, prediction score drift, and automated retraining alert status."""
    ref_stats = bundle["training_reference_stats"]
    pipe = bundle["champion_pipeline"]
    win_eng = engineer_domain_features(window_raw)

    psi_warn = float(mon_cfg["psi_warning_threshold"])
    psi_crit = float(mon_cfg["psi_critical_threshold"])
    ks_alpha = float(mon_cfg["ks_alpha"])
    chi2_alpha = float(mon_cfg["chi2_alpha"])
    min_crit_feats = int(mon_cfg["retraining_trigger_min_critical_features"])

    numeric_drift: dict[str, Any] = {}
    critical_features: list[str] = []
    warning_features: list[str] = []

    for col in MODEL_NUMERIC_COLS:
        if col not in ref_stats["numeric"]:
            continue
        r = ref_stats["numeric"][col]
        actual_vals = win_eng[col].to_numpy(dtype=float)
        train_vals = train_eng[col].dropna().to_numpy(dtype=float)
        psi = compute_numeric_psi(r["bin_proportions"], r["bin_edges"], actual_vals)
        clean_act = actual_vals[~np.isnan(actual_vals)]
        ks_stat, ks_p = ks_2samp(train_vals, clean_act) if len(clean_act) > 0 else (0.0, 1.0)
        status = "CRITICAL" if psi >= psi_crit else ("WARNING" if psi >= psi_warn else "NOMINAL")
        if status == "CRITICAL":
            critical_features.append(col)
        elif status == "WARNING":
            warning_features.append(col)
        numeric_drift[col] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": float(ks_p),
            "ks_significant": bool(ks_p < ks_alpha),
            "status": status,
        }

    categorical_drift: dict[str, Any] = {}
    for col in MODEL_CATEGORICAL_COLS:
        psi, chi2_p = compute_categorical_psi_and_chi2(
            ref_stats["categorical"][col]["proportions"], win_eng[col]
        )
        status = "CRITICAL" if psi >= psi_crit else ("WARNING" if psi >= psi_warn else "NOMINAL")
        if status == "CRITICAL":
            critical_features.append(col)
        elif status == "WARNING":
            warning_features.append(col)
        categorical_drift[col] = {
            "psi": round(psi, 4),
            "chi2_pvalue": float(chi2_p),
            "chi2_significant": bool(chi2_p < chi2_alpha),
            "status": status,
        }

    # Prediction score distribution drift
    win_probs = pipe.predict_proba(win_eng)[:, 1]
    prob_ref = ref_stats["prediction_probability"]
    pred_psi = compute_numeric_psi(prob_ref["bin_proportions"], prob_ref["bin_edges"], win_probs)
    pred_status = (
        "CRITICAL"
        if pred_psi >= float(mon_cfg["prediction_psi_critical"])
        else ("WARNING" if pred_psi >= psi_warn else "NOMINAL")
    )

    retrain_triggered = (len(critical_features) >= min_crit_feats) or (pred_status == "CRITICAL")
    overall_severity = (
        "CRITICAL_RETRAIN"
        if retrain_triggered
        else ("WARNING" if (warning_features or critical_features) else "NOMINAL")
    )

    return {
        "window_name": window_name,
        "rows": int(len(window_raw)),
        "overall_status": overall_severity,
        "retraining_triggered": bool(retrain_triggered),
        "critical_feature_count": len(critical_features),
        "critical_features": critical_features,
        "warning_features": warning_features,
        "prediction_drift": {
            "psi": round(pred_psi, 4),
            "mean_prob": round(float(np.mean(win_probs)), 4),
            "positive_rate_at_threshold": round(float(np.mean(win_probs >= float(bundle["optimal_threshold"]))), 4),
            "status": pred_status,
        },
        "numeric_drift": numeric_drift,
        "categorical_drift": categorical_drift,
    }


def run_drift_monitoring(
    config_path: str | Path = "configs/config.yaml",
    report_path: str | Path | None = None,
    plot_path: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])
    plots_dir = Path(cfg["artifacts"]["plots_dir"])
    out_plot = Path(plot_path) if plot_path is not None else plots_dir / "drift_monitoring_simulation.png"
    out_report = Path(report_path) if report_path is not None else Path(cfg["artifacts"]["drift_report_path"])
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(cfg["artifacts"]["joblib_bundle_path"])
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    train_eng = engineer_domain_features(train_df)

    # Regime 1: Nominal Holdout (unmodified test partition)
    w_nominal = test_df.copy()

    # Regime 2: Moderate Cohort Price Shift (25% of subscribers receive +15% monthly tariff bump)
    rng_mod = np.random.default_rng(int(cfg["project"]["random_state"]) + 1)
    w_moderate = test_df.copy()
    mod_mask = rng_mod.random(len(w_moderate)) < 0.25
    w_moderate.loc[mod_mask, "MonthlyCharges"] = pd.to_numeric(w_moderate.loc[mod_mask, "MonthlyCharges"]) * 1.15

    # Regime 3: Severe Macro Shift (new customer acquisition wave: low tenure, Month-to-month + Fiber + Electronic check)
    rng = np.random.default_rng(int(cfg["project"]["random_state"]))
    w_severe = test_df.copy()
    w_severe["tenure"] = np.clip(rng.integers(1, 13, size=len(w_severe)), 0, 120)
    w_severe["MonthlyCharges"] = pd.to_numeric(w_severe["MonthlyCharges"]) * 1.40
    w_severe["TotalCharges"] = w_severe["tenure"] * w_severe["MonthlyCharges"]
    mask_shift = rng.random(len(w_severe)) < 0.70
    w_severe.loc[mask_shift, "Contract"] = "Month-to-month"
    w_severe.loc[mask_shift, "InternetService"] = "Fiber optic"
    w_severe.loc[mask_shift, "PaymentMethod"] = "Electronic check"

    mon_cfg = cfg["monitoring"]
    regimes = [
        evaluate_drift_window("Regime 1: Nominal Holdout", train_eng, w_nominal, bundle, mon_cfg),
        evaluate_drift_window("Regime 2: Price Inflation Shift", train_eng, w_moderate, bundle, mon_cfg),
        evaluate_drift_window("Regime 3: Severe Acquisition Shift", train_eng, w_severe, bundle, mon_cfg),
    ]

    # Plot PSI bar chart (log-scale) across key raw, engineered, categorical & prediction features
    key_feats = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "avg_monthly_charge",
        "charge_over_historical_diff",
        "Contract",
        "InternetService",
        "PaymentMethod",
    ]
    display_names = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "avg_monthly_charge",
        "charge_over_hist_diff",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "Predicted Prob",
    ]
    x = np.arange(len(key_feats) + 1)
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.8, 4.3), dpi=300)
    colors = ["#0d9488", "#d97706", "#dc2626"]
    for i, reg in enumerate(regimes):
        vals = []
        for f in key_feats:
            if f in reg["numeric_drift"]:
                vals.append(max(reg["numeric_drift"][f]["psi"], 1e-4))
            else:
                vals.append(max(reg["categorical_drift"][f]["psi"], 1e-4))
        vals.append(max(reg["prediction_drift"]["psi"], 1e-4))
        bars = ax.bar(x + (i - 1) * width, vals, width=width, color=colors[i], label=reg["window_name"], alpha=0.9)
        if i == 1:
            # Annotate Regime 2 localized inflation spike on charge_over_historical_diff
            idx_cd = key_feats.index("charge_over_historical_diff")
            b_cd = bars[idx_cd]
            h_cd = reg["numeric_drift"]["charge_over_historical_diff"]["psi"]
            ax.text(
                b_cd.get_x() + b_cd.get_width() / 2 - 0.045,
                h_cd * 1.32,
                f"{h_cd:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#92400e",
            )

    ax.set_yscale("log")
    ax.set_ylim(1e-4, 160.0)
    ax.axhline(float(mon_cfg["psi_warning_threshold"]), color="#f59e0b", linestyle="--", linewidth=1.3, label="PSI Warning (0.10)")
    ax.axhline(float(mon_cfg["psi_critical_threshold"]), color="#991b1b", linestyle="-.", linewidth=1.5, label="PSI Critical (0.20)")
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, rotation=20, ha="right", fontsize=8.3)
    ax.set_ylabel("Population Stability Index (PSI, log scale)")
    ax.set_title("Operational Drift Monitoring: Feature & Prediction PSI Across Regimes (Log Scale)", fontweight="bold")
    ax.grid(axis="y", which="both", alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.8, ncol=2)
    plt.tight_layout()
    plt.savefig(out_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)

    report = {
        "thresholds": mon_cfg,
        "regimes": regimes,
    }
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for reg in regimes:
        print(
            f"{reg['window_name']} -> status={reg['overall_status']}, "
            f"retrain={reg['retraining_triggered']}, crit_feats={reg['critical_feature_count']}, "
            f"pred_psi={reg['prediction_drift']['psi']}"
        )
    return report


if __name__ == "__main__":
    run_drift_monitoring()
