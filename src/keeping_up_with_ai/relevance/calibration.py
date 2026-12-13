"""
Probability calibration metrics and threshold-region utilities.
"""

from __future__ import annotations

import numpy as np


def compute_brier_score(y_true: list[int] | np.ndarray, y_prob: list[float] | np.ndarray) -> float:
    """Compute Brier score (mean squared probability error; lower is better)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(yt) == 0:
        return 0.0
    return float(np.mean((yp - yt) ** 2))


def compute_ece(
    y_true: list[int] | np.ndarray,
    y_prob: list[float] | np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(yt) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(yt[mask]))
        bin_conf = float(np.mean(yp[mask]))
        ece += (float(np.sum(mask)) / len(yt)) * abs(bin_acc - bin_conf)
    return float(ece)


def classify_confidence_region(
    prob: float,
    *,
    low_threshold: float = 0.25,
    high_threshold: float = 0.60,
) -> str:
    """
    Partition predicted relevance probability into three explicit decision regions:
    - `CONFIDENTLY_RELEVANT`: prob >= high_threshold
    - `UNCERTAIN`: low_threshold <= prob < high_threshold
    - `CONFIDENTLY_LOW_RELEVANCE`: prob < low_threshold
    """
    if prob >= high_threshold:
        return "CONFIDENTLY_RELEVANT"
    if prob < low_threshold:
        return "CONFIDENTLY_LOW_RELEVANCE"
    return "UNCERTAIN"
