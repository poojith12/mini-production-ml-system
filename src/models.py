"""Custom interpretable baseline / production fallback estimator."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class HeuristicChurnRule(BaseEstimator, ClassifierMixin):
    """Interpretable domain-heuristic churn risk estimator fitted on Training data.

    Serves dual purpose:
    1. Phase 2 interpretable ground-truth baseline.
    2. Phase 3/4 deterministic fallback engine when the primary ML model fails.

    Risk points (0..5) are assigned from domain-verified churn drivers:
      +2 if Contract == 'Month-to-month'
      +1 if InternetService == 'Fiber optic'
      +1 if PaymentMethod == 'Electronic check'
      +1 if tenure <= 12 months
    Empirical churn probability for each risk bucket [0..5] is fitted strictly on
    the training partition with empirical-Bayes (m-estimate) smoothing toward the training prior.
    """

    def __init__(self, prior_fallback: float = 0.2654) -> None:
        self.prior_fallback = prior_fallback
        self.classes_ = np.array([0, 1], dtype=int)
        self.bucket_probs_: dict[int, float] = {}

    @staticmethod
    def compute_risk_scores(df: pd.DataFrame) -> np.ndarray:
        contract = df["Contract"].astype(str).to_numpy()
        internet = df["InternetService"].astype(str).to_numpy()
        payment = df["PaymentMethod"].astype(str).to_numpy()
        tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(12.0).to_numpy()

        scores = np.zeros(len(df), dtype=int)
        scores += np.where(contract == "Month-to-month", 2, 0)
        scores += np.where(internet == "Fiber optic", 1, 0)
        scores += np.where(payment == "Electronic check", 1, 0)
        scores += np.where(tenure <= 12.0, 1, 0)
        return scores

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HeuristicChurnRule":
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1], dtype=int)
        global_prior = float(np.mean(y_arr)) if len(y_arr) > 0 else self.prior_fallback
        self.prior_fallback = global_prior

        scores = self.compute_risk_scores(X)
        bucket_probs: dict[int, float] = {}
        for bucket in range(6):
            mask = scores == bucket
            n_b = int(np.sum(mask))
            pos_b = int(np.sum(y_arr[mask])) if n_b > 0 else 0
            # Empirical-Bayes (m-estimate) shrinkage toward training prior (pseudo-count m = 5)
            bucket_probs[bucket] = float((pos_b + 5.0 * global_prior) / (n_b + 5.0))
        self.bucket_probs_ = bucket_probs
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        scores = self.compute_risk_scores(X)
        pos_probs = np.array(
            [self.bucket_probs_.get(int(s), self.prior_fallback) for s in scores],
            dtype=np.float64,
        )
        neg_probs = 1.0 - pos_probs
        return np.column_stack([neg_probs, pos_probs])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)
