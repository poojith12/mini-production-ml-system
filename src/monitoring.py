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
from sklearn.metrics import average_precision_score

from src.data_pipeline import load_config
from src.features import MODEL_CATEGORICAL_COLS, MODEL_NUMERIC_COLS, TARGET_COL, engineer_domain_features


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
        else ("WARNING" if (warning_features or critical_features or pred_status == "WARNING") else "NOMINAL")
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


def evaluate_rolling_stream(
    train_eng: pd.DataFrame,
    test_df: pd.DataFrame,
    bundle: dict[str, Any],
    mon_cfg: dict[str, Any],
    seed: int = 42,
    ref_pr_auc: float = 0.6648,
) -> list[dict[str, Any]]:
    """Simulate a 6-window longitudinal scoring stream (n=250/window) with progressive shift and delayed KPIs."""
    rng = np.random.default_rng(seed + 100)
    win_size = 250
    pipe = bundle["champion_pipeline"]
    stream_results: list[dict[str, Any]] = []

    def _sample_window(step_idx: int) -> pd.DataFrame:
        idx = rng.choice(len(test_df), size=win_size, replace=False)
        return test_df.iloc[idx].reset_index(drop=True).copy()

    def _apply_acq_shift(df_in: pd.DataFrame, frac: float = 0.65) -> pd.DataFrame:
        out = df_in.copy()
        out["tenure"] = np.clip(rng.integers(1, 13, size=len(out)), 0, 120)
        out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"]) * 1.38
        out["TotalCharges"] = out["tenure"] * out["MonthlyCharges"]
        mask = rng.random(len(out)) < frac
        out.loc[mask, "Contract"] = "Month-to-month"
        out.loc[mask, "InternetService"] = "Fiber optic"
        out.loc[mask, "PaymentMethod"] = "Electronic check"
        return out

    w1 = _sample_window(1)
    w2 = _sample_window(2)

    # W3: Progressive mild tariff creep (16% receive +12% MonthlyCharges -> soft WARNING)
    w3 = _sample_window(3)
    m3 = rng.random(len(w3)) < 0.16
    w3.loc[m3, "MonthlyCharges"] = pd.to_numeric(w3.loc[m3, "MonthlyCharges"]) * 1.12

    # W4: Broad tariff inflation (35% receive +20% MonthlyCharges -> single-feature CRITICAL, window WARNING)
    w4 = _sample_window(4)
    m4 = rng.random(len(w4)) < 0.35
    w4.loc[m4, "MonthlyCharges"] = pd.to_numeric(w4.loc[m4, "MonthlyCharges"]) * 1.20

    # W5: Acquisition cohort shift -> multi-feature & prediction CRITICAL_RETRAIN
    w5 = _apply_acq_shift(_sample_window(5), frac=0.65)

    # W6: Sustained shift + simulated delayed 30-day outcome concept drift
    w6 = _apply_acq_shift(_sample_window(6), frac=0.65)

    specs = [
        ("W1 (Nominal Baseline)", "Baseline Holdout Batch", w1, False),
        ("W2 (Nominal Steady)", "Steady Production Batch", w2, False),
        ("W3 (Tariff Creep)", "16% +12% Monthly Tariff", w3, False),
        ("W4 (Tariff Inflation)", "35% +20% Monthly Tariff", w4, False),
        ("W5 (Cohort Shift)", "65% Short-Tenure Fiber Wave", w5, False),
        ("W6 (Concept Drift)", "Shift + Delayed Label Drift", w6, True),
    ]

    for win_name, regime_desc, w_df, inject_concept_drift in specs:
        diag = evaluate_drift_window(win_name, train_eng, w_df, bundle, mon_cfg)
        probs = pipe.predict_proba(engineer_domain_features(w_df))[:, 1]
        y_realized = w_df[TARGET_COL].to_numpy(dtype=int).copy()
        if inject_concept_drift:
            # Simulate unmodeled competitor promo causing churn among mid/low-risk accounts
            promo_mask = (probs < 0.55) & (rng.random(len(w_df)) < 0.30)
            y_realized[promo_mask] = 1
        realized_pr_auc = round(float(average_precision_score(y_realized, probs)), 4)
        pr_auc_drop = round(ref_pr_auc - realized_pr_auc, 4)
        delayed_kpi_alert = bool(realized_pr_auc < ref_pr_auc * 0.95)
        stream_results.append(
            {
                "window_id": win_name.split()[0],
                "window_name": win_name,
                "description": regime_desc,
                "rows": int(len(w_df)),
                "overall_status": diag["overall_status"],
                "retraining_triggered": diag["retraining_triggered"],
                "bill_diff_psi": diag["numeric_drift"]["charge_over_historical_diff"]["psi"],
                "tenure_psi": diag["numeric_drift"]["tenure"]["psi"],
                "monthly_psi": diag["numeric_drift"]["MonthlyCharges"]["psi"],
                "pred_psi": diag["prediction_drift"]["psi"],
                "critical_feature_count": diag["critical_feature_count"],
                "warning_feature_count": len(diag["warning_features"]),
                "simulated_realized_pr_auc": realized_pr_auc,
                "pr_auc_delta_vs_ref": round(-pr_auc_drop, 4),
                "delayed_kpi_alert": delayed_kpi_alert,
            }
        )
    return stream_results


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
    rolling_stream = evaluate_rolling_stream(
        train_eng=train_eng,
        test_df=test_df,
        bundle=bundle,
        mon_cfg=mon_cfg,
        seed=int(cfg["project"]["random_state"]),
    )

    # Dual-panel plot: (Left) 3 Controlled Regimes Log-PSI, (Right) 6-Window Simulated Rolling Stream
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

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.35), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    ax = axes[0]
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
            idx_cd = key_feats.index("charge_over_historical_diff")
            b_cd = bars[idx_cd]
            h_cd = reg["numeric_drift"]["charge_over_historical_diff"]["psi"]
            ax.text(
                b_cd.get_x() + b_cd.get_width() / 2 - 0.11,
                h_cd * 1.38,
                f"{h_cd:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#92400e",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=5,
            )

    ax.set_yscale("log")
    ax.set_ylim(1e-4, 160.0)
    ax.axhline(float(mon_cfg["psi_warning_threshold"]), color="#f59e0b", linestyle="--", linewidth=1.2, label="PSI Warning (0.10)")
    ax.axhline(float(mon_cfg["psi_critical_threshold"]), color="#991b1b", linestyle="-.", linewidth=1.4, label="PSI Critical (0.20)")
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, rotation=24, ha="right", fontsize=7.6)
    ax.set_ylabel("Population Stability Index (PSI, log scale)")
    ax.set_title("Controlled 3-Regime PSI Audit (Log Scale)", fontweight="bold", fontsize=9.8)
    ax.grid(axis="y", which="both", alpha=0.22)
    ax.legend(loc="upper left", fontsize=6.9, ncol=2)

    # Right panel: Rolling Stream W1-W6
    ax_r = axes[1]
    xw = np.arange(len(rolling_stream))
    w_labels = [w["window_id"] for w in rolling_stream]
    bd_vals = [max(w["bill_diff_psi"], 1e-3) for w in rolling_stream]
    ten_vals = [max(w["tenure_psi"], 1e-3) for w in rolling_stream]
    pr_vals = [max(w["pred_psi"], 1e-3) for w in rolling_stream]

    ax_r.plot(xw, bd_vals, marker="o", linewidth=2.0, color="#d97706", label="BillDiff PSI")
    ax_r.plot(xw, ten_vals, marker="s", linewidth=1.8, color="#2563eb", label="Tenure PSI")
    ax_r.plot(xw, pr_vals, marker="^", linewidth=1.8, color="#dc2626", label="Pred Score PSI")
    ax_r.axhline(float(mon_cfg["psi_warning_threshold"]), color="#f59e0b", linestyle="--", linewidth=1.2, label="Warning (0.10)")
    ax_r.axhline(float(mon_cfg["psi_critical_threshold"]), color="#991b1b", linestyle="-.", linewidth=1.4, label="Critical (0.20)")
    for idx_w, w in enumerate(rolling_stream):
        tag = "NOM" if w["overall_status"] == "NOMINAL" else ("WARN" if w["overall_status"] == "WARNING" else "CRIT")
        top_y = max(bd_vals[idx_w], ten_vals[idx_w], pr_vals[idx_w])
        ax_r.text(idx_w, top_y * 1.38, tag, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e293b")
    ax_r.set_yscale("log")
    ax_r.set_ylim(1e-3, 120.0)
    ax_r.set_xticks(xw)
    ax_r.set_xticklabels(w_labels, fontsize=8.5)
    ax_r.set_ylabel("Window PSI (log scale)")
    ax_r.set_title("Simulated Rolling-Window Stream (n=250/window)", fontweight="bold", fontsize=9.8)
    ax_r.grid(axis="y", which="both", alpha=0.22)
    ax_r.legend(loc="upper left", fontsize=7.0, ncol=2)

    plt.tight_layout()
    plt.savefig(out_plot, dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)

    report = {
        "thresholds": mon_cfg,
        "regimes": regimes,
        "rolling_stream": rolling_stream,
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
