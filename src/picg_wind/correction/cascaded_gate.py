"""Plane III Back-End: Three-stage cascaded amplitude calibration, saturation & 4D bilinear gate (Eqs. 6-13, 15-16)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from picg_wind.anchor.interface import validate_anchor_state_frame

DIRECTION_MODES = ("CorrectionDirection", "RiskDirection", "AnchorDirection")


def calibrate_candidate_amplitude(p_current: np.ndarray, c_eta: np.ndarray, kappa: float) -> np.ndarray:
    """Stage 1 Operator (Eq. 6): Linear step de-shrinkage around observed p_t projected onto [0, 1]."""
    p_cur = np.asarray(p_current, dtype=float)
    c_mix = np.asarray(c_eta, dtype=float)
    return np.clip(p_cur + float(kappa) * (c_mix - p_cur), 0.0, 1.0)


def compute_bounded_residual(c_kappa: np.ndarray, p_anchor: np.ndarray, d_max: float = 0.12) -> np.ndarray:
    """Stage 2 Operator (Eq. 7): Symmetric non-expansive saturation |delta_t| <= d_max."""
    if d_max <= 0.0:
        raise ValueError(f"Saturation bound d_max must be positive, got {d_max}.")
    return np.clip(np.asarray(c_kappa, dtype=float) - np.asarray(p_anchor, dtype=float), -float(d_max), float(d_max))


def compute_direction_variable(
    mode: str,
    delta_t: np.ndarray,
    p_anchor: np.ndarray,
    p_current: np.ndarray,
    pi_up: np.ndarray,
) -> np.ndarray:
    """Stage 3 Routing Direction Variable u_t in [0, 1] (Eq. 8)."""
    if mode == "CorrectionDirection":
        return (np.asarray(delta_t, dtype=float) >= 0.0).astype(float)
    if mode == "RiskDirection":
        return np.clip(np.asarray(pi_up, dtype=float), 0.0, 1.0)
    if mode == "AnchorDirection":
        return (np.asarray(p_anchor, dtype=float) - np.asarray(p_current, dtype=float) >= 0.0).astype(float)
    raise ValueError(f"Unknown direction routing mode '{mode}'. Expected one of {DIRECTION_MODES}.")


def build_affine_basis_matrix(
    anchor_frame: pd.DataFrame,
    c_kappa: np.ndarray,
    mode: str = "CorrectionDirection",
    d_max: float = 0.12,
) -> np.ndarray:
    """Construct N x 4 sample basis matrix Z whose rows are z_t^T (Section 2.5, Eq. 15).

    For any weight vector w in [0, 1]^4, p_{t+1|t}(w) = p_A + z_t^T w (Eq. 16) holds identically.
    """
    validate_anchor_state_frame(anchor_frame)
    p_cur = anchor_frame["p_current"].to_numpy(dtype=float)
    p_anc = anchor_frame["p_anchor"].to_numpy(dtype=float)
    q_t = np.clip(anchor_frame["q_risk"].to_numpy(dtype=float), 0.0, 1.0)
    pi_up = np.clip(anchor_frame["pi_up"].to_numpy(dtype=float), 0.0, 1.0)
    a_t = (anchor_frame["quality_score"].to_numpy(dtype=float) > 0.0).astype(float)  # Eq. (10)

    delta_t = compute_bounded_residual(c_kappa, p_anc, d_max=d_max)                  # Eq. (7)
    u_t = compute_direction_variable(mode, delta_t, p_anc, p_cur, pi_up)             # Eq. (8)
    gated_delta = a_t * delta_t

    return np.column_stack([
        gated_delta * u_t * (1.0 - q_t),
        gated_delta * u_t * q_t,
        gated_delta * (1.0 - u_t) * (1.0 - q_t),
        gated_delta * (1.0 - u_t) * q_t,
    ])


def apply_cascaded_bilinear_gate(
    anchor_frame: pd.DataFrame,
    c_eta: np.ndarray,
    kappa: float,
    mode: str,
    weights: np.ndarray,
    d_max: float = 0.12,
) -> pd.DataFrame:
    """Execute full Plane-III online forward pass (Eqs. 6-13)."""
    validate_anchor_state_frame(anchor_frame)
    w = np.asarray(weights, dtype=float)
    if w.shape != (4,) or ((w < -1e-7) | (w > 1.0 + 1e-7)).any():
        raise ValueError(f"Adoption weights must lie in [0, 1]^4, got {w}.")

    p_cur = anchor_frame["p_current"].to_numpy(dtype=float)
    p_anc = anchor_frame["p_anchor"].to_numpy(dtype=float)
    q_t = np.clip(anchor_frame["q_risk"].to_numpy(dtype=float), 0.0, 1.0)
    pi_up = np.clip(anchor_frame["pi_up"].to_numpy(dtype=float), 0.0, 1.0)

    c_kappa = calibrate_candidate_amplitude(p_cur, c_eta, kappa=kappa)               # Eq. (6)
    delta_t = compute_bounded_residual(c_kappa, p_anc, d_max=d_max)                  # Eq. (7)
    u_t = compute_direction_variable(mode, delta_t, p_anc, p_cur, pi_up)             # Eq. (8)

    # Bilinear risk-direction score s_t in [0, 1] (Eq. 9)
    s_t = (w[0] * (1.0 - q_t) + w[1] * q_t) * u_t + (w[2] * (1.0 - q_t) + w[3] * q_t) * (1.0 - u_t)
    a_t = (anchor_frame["quality_score"].to_numpy(dtype=float) > 0.0).astype(float)  # Eq. (10)
    gamma_t = a_t * s_t                                                              # Eq. (11)
    p_hat = p_anc + gamma_t * delta_t                                                # Eq. (12)

    return pd.DataFrame({
        "p_anchor": p_anc,
        "c_kappa": c_kappa,
        "delta_t": delta_t,
        "u_t": u_t,
        "s_t": s_t,
        "a_t": a_t,
        "gamma_t": gamma_t,
        "injected_increment": gamma_t * delta_t,
        "p_hat": p_hat,
    })
