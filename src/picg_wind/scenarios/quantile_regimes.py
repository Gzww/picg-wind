"""Non-parametric quantile operational scenarios & paired relative improvement (Section 1.2 & Eq. 1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class QuantileScenarioThresholds:
    """Train-locked step-ramp magnitude thresholds (tau_90, tau_95)."""

    tau_high_vol: float
    tau_extreme: float
    q_high_vol: float = 0.90
    q_extreme: float = 0.95


def fit_train_quantile_thresholds(
    p_current_train: np.ndarray,
    p_next_train: np.ndarray,
    q_high_vol: float = 0.90,
    q_extreme: float = 0.95,
) -> QuantileScenarioThresholds:
    """Fit step-ramp quantile thresholds strictly on valid training pairs (Section 1.2)."""
    dp = np.asarray(p_next_train, dtype=float) - np.asarray(p_current_train, dtype=float)
    valid_abs = np.abs(dp[np.isfinite(dp)])
    if len(valid_abs) == 0:
        raise ValueError("No valid training step differentials available to fit quantile thresholds.")
    t90 = float(np.quantile(valid_abs, q_high_vol))
    t95 = float(np.quantile(valid_abs, q_extreme))
    return QuantileScenarioThresholds(tau_high_vol=t90, tau_extreme=t95, q_high_vol=q_high_vol, q_extreme=q_extreme)


def assign_operational_scenarios(
    p_current: np.ndarray,
    p_next: np.ndarray,
    thresholds: QuantileScenarioThresholds,
) -> dict[str, np.ndarray]:
    """Partition valid evaluation pairs into operational scenarios (Section 1.2)."""
    dp = np.asarray(p_next, dtype=float) - np.asarray(p_current, dtype=float)
    valid = np.isfinite(dp)
    abs_dp = np.abs(dp)
    is_high = valid & (abs_dp >= thresholds.tau_high_vol)
    is_ext = valid & (abs_dp >= thresholds.tau_extreme)
    return {
        "Overall": valid,
        "Normal": valid & (abs_dp < thresholds.tau_high_vol),
        "HighVolatility": is_high,
        "HighVolatility-Up": is_high & (dp > 0.0),
        "HighVolatility-Down": is_high & (dp < 0.0),
        "ExtremeRamp": is_ext,
        "ExtremeRamp-Up": is_ext & (dp > 0.0),
        "ExtremeRamp-Down": is_ext & (dp < 0.0),
    }


def paired_relative_improvement_pct(e_ref: float, e_model: float) -> float:
    """Compute paired relative error reduction Imp(%) = 100 * (E_ref - E_model) / E_ref (Eq. 1)."""
    if e_ref <= 0.0 or not np.isfinite(e_ref):
        raise ValueError(f"Reference error must be positive and finite, got {e_ref}.")
    return float(100.0 * (e_ref - e_model) / e_ref)
