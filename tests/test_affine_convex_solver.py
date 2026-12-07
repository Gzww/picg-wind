"""Unit tests verifying Plane-IV strictly convex reduction, guardrail satisfaction, and 3-tier fallback."""
from __future__ import annotations

import numpy as np

from picg_wind.anchor import AnchorForecastState
from picg_wind.convex_solver import GuardrailConfig, select_parameters_via_convex_program
from picg_wind.scenarios import assign_operational_scenarios, fit_train_quantile_thresholds


def _synthetic_validation_problem(n: int = 800, beneficial_physics: bool = True):
    rng = np.random.default_rng(3407)
    p_cur = np.clip(0.45 + 0.25 * np.sin(np.linspace(0, 30, n)), 0.05, 0.95)
    dp_true = rng.normal(0.0, 0.02, n)
    ramp_idx = rng.choice(np.arange(n), size=110, replace=False)
    dp_true[ramp_idx] += rng.choice([-0.14, 0.14], size=110)
    p_true = np.clip(p_cur + dp_true, 0.0, 1.0)

    thresholds = fit_train_quantile_thresholds(p_cur[:400], p_true[:400])
    # Anchor lags behind true changes
    p_anchor = np.clip(p_cur + 0.15 * dp_true + rng.normal(0.0, 0.008, n), 0.0, 1.0)
    c_temp = np.clip(p_cur + 0.22 * dp_true + rng.normal(0.0, 0.012, n), 0.0, 1.0)
    if beneficial_physics:
        c_phys = np.clip(p_cur + 0.78 * dp_true + rng.normal(0.0, 0.006, n), 0.0, 1.0)
    else:
        # Pure adversarial noise candidate -> convex feasible set under strict normal improvement must be empty!
        c_phys = np.clip(1.0 - p_true, 0.0, 1.0)
        c_temp = np.clip(1.0 - p_true, 0.0, 1.0)

    q_risk = np.clip(np.abs(dp_true) / 0.15, 0.05, 0.98)
    pi_up = (dp_true >= 0.0).astype(float) * 0.8 + 0.1
    anchor_df = AnchorForecastState(
        sample_row=np.arange(24, 24 + n),
        p_current=p_cur,
        p_anchor=p_anchor,
        q_risk=q_risk,
        pi_up=pi_up,
        quality_score=np.ones(n, dtype=float),
    ).to_dataframe()
    return anchor_df, p_true, c_temp, c_phys, thresholds


def test_convex_program_finds_guardrail_compliant_gain() -> None:
    anchor_df, p_true, c_temp, c_phys, thresholds = _synthetic_validation_problem(beneficial_physics=True)
    cfg = GuardrailConfig(normal_min_gain=0.005, ramp_direction_max_deg=0.0025)
    res = select_parameters_via_convex_program(
        anchor_df, p_true, c_temp, c_phys, thresholds=thresholds, cfg=cfg
    )
    assert res.feasible is True
    assert res.governance_tier == "TIER1_PHYSICAL_INCREMENT_OPTIMAL"
    assert res.eta > 0.0

    # Verify selected weights satisfy normal improvement >= 0.5% on the calibration second half
    cut = len(anchor_df) // 2
    from picg_wind.correction import apply_cascaded_bilinear_gate

    c_eta_cal = c_temp[cut:] + res.eta * (c_phys[cut:] - c_temp[cut:])
    pred_df = apply_cascaded_bilinear_gate(
        anchor_df.iloc[cut:].reset_index(drop=True),
        c_eta_cal,
        kappa=res.kappa,
        mode=res.direction_mode,
        weights=res.weights,
        d_max=cfg.d_max,
    )
    sc = assign_operational_scenarios(
        anchor_df["p_current"].to_numpy()[cut:], p_true[cut:], thresholds
    )
    norm_m = sc["Normal"]
    anc_norm_rmse = float(np.sqrt(np.mean((anchor_df["p_anchor"].to_numpy()[cut:][norm_m] - p_true[cut:][norm_m]) ** 2)))
    new_norm_rmse = float(np.sqrt(np.mean((pred_df["p_hat"].to_numpy()[norm_m] - p_true[cut:][norm_m]) ** 2)))
    assert (anc_norm_rmse - new_norm_rmse) / anc_norm_rmse >= 0.005 - 1e-5


def test_empty_feasible_set_triggers_exact_zero_weight_anchor_fallback() -> None:
    anchor_df, p_true, c_temp, c_phys, thresholds = _synthetic_validation_problem(beneficial_physics=False)
    cfg = GuardrailConfig(normal_min_gain=0.02, ramp_direction_max_deg=0.001)
    res = select_parameters_via_convex_program(
        anchor_df, p_true, c_temp, c_phys, thresholds=thresholds, cfg=cfg
    )
    assert res.feasible is False
    assert res.governance_tier == "TIER3_ZERO_WEIGHT_ANCHOR_FALLBACK"
    np.testing.assert_allclose(res.weights, np.zeros(4), atol=0.0)
