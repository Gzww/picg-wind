"""Unit tests verifying Plane-III physical safety properties (Eqs. 4-13) and affine identity (Eqs. 15-16)."""
from __future__ import annotations

import numpy as np

from picg_wind.anchor import AnchorForecastState
from picg_wind.correction import (
    DIRECTION_MODES,
    apply_cascaded_bilinear_gate,
    build_affine_basis_matrix,
    calibrate_candidate_amplitude,
)


def _sample_anchor_frame(n: int = 200):
    rng = np.random.default_rng(7)
    quality = rng.uniform(0.0, 1.0, n)
    quality[::11] = 0.0  # Simulate sensor outage / invalid mask episodes
    return AnchorForecastState(
        sample_row=np.arange(24, 24 + n),
        p_current=rng.uniform(0.0, 1.0, n),
        p_anchor=rng.uniform(0.0, 1.0, n),
        q_risk=rng.uniform(0.0, 1.0, n),
        pi_up=rng.uniform(0.0, 1.0, n),
        quality_score=quality,
    ).to_dataframe()


def test_non_expansive_bound_and_unit_interval_invariance() -> None:
    rng = np.random.default_rng(99)
    frame = _sample_anchor_frame(250)
    c_eta = rng.uniform(0.0, 1.0, len(frame))
    w = np.array([0.85, 0.40, 0.65, 0.15])
    d_max = 0.12

    out = apply_cascaded_bilinear_gate(
        frame, c_eta, kappa=1.75, mode="CorrectionDirection", weights=w, d_max=d_max
    )

    # 1. Non-expansive perturbation envelope |p_{t+1|t} - p_A| <= d_max (Eq. 13)
    assert float(np.max(np.abs(out["p_hat"] - out["p_anchor"]))) <= d_max + 1e-12

    # 2. Convex combination range invariance p_{t+1|t} in [min(p_A, c_t^kappa), max(p_A, c_t^kappa)] subset [0, 1]
    lo = np.minimum(out["p_anchor"], out["c_kappa"]) - 1e-12
    hi = np.maximum(out["p_anchor"], out["c_kappa"]) + 1e-12
    assert ((out["p_hat"] >= lo) & (out["p_hat"] <= hi)).all()
    assert ((out["p_hat"] >= 0.0) & (out["p_hat"] <= 1.0)).all()

    # 3. Instantaneous lossless anchor return when quality_score == 0 (a_t = 0)
    degraded = frame["quality_score"].to_numpy() <= 0.0
    np.testing.assert_allclose(out.loc[degraded, "p_hat"], out.loc[degraded, "p_anchor"], atol=1e-15)


def test_exact_affine_parameterization_identity_across_all_modes() -> None:
    rng = np.random.default_rng(2026)
    frame = _sample_anchor_frame(180)
    c_eta = rng.uniform(0.0, 1.0, len(frame))
    w = rng.uniform(0.0, 1.0, 4)

    for mode in DIRECTION_MODES:
        c_kap = calibrate_candidate_amplitude(frame["p_current"].to_numpy(), c_eta, kappa=1.25)
        Z = build_affine_basis_matrix(frame, c_kap, mode=mode, d_max=0.12)
        p_affine = frame["p_anchor"].to_numpy() + Z @ w  # Eq. (16)

        out_forward = apply_cascaded_bilinear_gate(
            frame, c_eta, kappa=1.25, mode=mode, weights=w, d_max=0.12
        )
        np.testing.assert_allclose(p_affine, out_forward["p_hat"].to_numpy(), atol=1e-14)
