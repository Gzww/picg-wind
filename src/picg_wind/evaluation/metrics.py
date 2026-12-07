"""Multi-scenario RMSE/MAE evaluation & circular moving-block bootstrap CI (Section 1.2 & Section 3.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from picg_wind.scenarios.quantile_regimes import (
    QuantileScenarioThresholds,
    assign_operational_scenarios,
    paired_relative_improvement_pct,
)


def evaluate_scenario_metrics(
    p_current: np.ndarray,
    p_true: np.ndarray,
    p_pred: np.ndarray,
    thresholds: QuantileScenarioThresholds,
    p_ref: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute per-scenario sample share, RMSE, MAE, and optional paired improvement over p_ref."""
    y = np.asarray(p_true, dtype=float)
    yhat = np.asarray(p_pred, dtype=float)
    yref = None if p_ref is None else np.asarray(p_ref, dtype=float)
    scenarios = assign_operational_scenarios(p_current, y, thresholds)
    n_total = max(1, int(scenarios["Overall"].sum()))

    rows = []
    for name, mask in scenarios.items():
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        err = yhat[mask] - y[mask]
        rmse = float(np.sqrt(np.mean(err * err)))
        mae = float(np.mean(np.abs(err)))
        rec: dict[str, float | int | str] = {
            "scenario": name,
            "n_samples": cnt,
            "share_pct": 100.0 * cnt / n_total,
            "rmse_pu": rmse,
            "mae_pu": mae,
        }
        if yref is not None:
            ref_err = yref[mask] - y[mask]
            ref_rmse = float(np.sqrt(np.mean(ref_err * ref_err)))
            ref_mae = float(np.mean(np.abs(ref_err)))
            rec["rmse_improvement_pct"] = paired_relative_improvement_pct(ref_rmse, rmse)
            rec["mae_improvement_pct"] = paired_relative_improvement_pct(ref_mae, mae)
        rows.append(rec)
    return pd.DataFrame(rows)


def circular_moving_block_bootstrap_ci(
    p_true: np.ndarray,
    p_ref: np.ndarray,
    p_model: np.ndarray,
    scenario_mask: np.ndarray,
    block_steps: int = 288,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Circular moving-block paired bootstrap 95% confidence interval for RMSE improvement (%) (Section 3.1).

    Default `block_steps=288` corresponds to 3 calendar days at 15-min resolution (96 steps/day * 3).
    """
    y = np.asarray(p_true, dtype=float)
    r_sq = (np.asarray(p_ref, dtype=float) - y) ** 2
    m_sq = (np.asarray(p_model, dtype=float) - y) ** 2
    msk = np.asarray(scenario_mask, dtype=bool)
    n = len(y)
    if int(msk.sum()) == 0:
        raise ValueError("Scenario mask has zero active samples.")

    point_ref = float(np.sqrt(np.mean(r_sq[msk])))
    point_mod = float(np.sqrt(np.mean(m_sq[msk])))
    point_imp = paired_relative_improvement_pct(point_ref, point_mod)

    b_len = min(max(1, int(block_steps)), n)
    n_blocks = int(np.ceil(n / b_len))
    rng = np.random.default_rng(seed)

    draws = np.empty(n_resamples, dtype=float)
    offsets = np.arange(b_len)[None, :]
    for b_idx in range(n_resamples):
        starts = rng.integers(0, n, size=(n_blocks, 1))
        idx = ((starts + offsets).ravel()[:n]) % n
        b_mask = msk[idx]
        if not b_mask.any():
            draws[b_idx] = point_imp
            continue
        ref_b = float(np.sqrt(np.mean(r_sq[idx][b_mask])))
        mod_b = float(np.sqrt(np.mean(m_sq[idx][b_mask])))
        draws[b_idx] = paired_relative_improvement_pct(ref_b, mod_b)

    lo = float(np.quantile(draws, alpha / 2.0))
    hi = float(np.quantile(draws, 1.0 - alpha / 2.0))
    return {
        "point_improvement_pct": point_imp,
        "ci_lower_pct": lo,
        "ci_upper_pct": hi,
        "significant_positive": float(lo > 0.0),
    }
