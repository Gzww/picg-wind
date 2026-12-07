"""Plane II: Parameter-locked physics-informed anchor forecast contract (Section 2.1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED_ANCHOR_COLUMNS = (
    "sample_row",
    "p_current",
    "p_anchor",
    "q_risk",
    "pi_up",
    "quality_score",
)

FORBIDDEN_FUTURE_COLUMNS = frozenset({
    "p_true",
    "delta_p_true",
    "y_high_vol",
    "y_extreme",
    "realized_direction",
})


@dataclass(frozen=True)
class AnchorForecastState:
    """Immutable forecast-origin outputs emitted by the parameter-locked Plane-II anchor at time t.

    Attributes
    ----------
    sample_row : np.ndarray
        Integer row indices in the causal feature frame corresponding to forecast origin t.
    p_current : np.ndarray
        Observed per-unit active power p_t in [0, 1] at forecast origin t.
    p_anchor : np.ndarray
        Frozen physics-informed Transformer base forecast p_A in [0, 1] for t+1.
    q_risk : np.ndarray
        Predicted high-volatility ramp state probability q_t in [0, 1].
    pi_up : np.ndarray
        Conditional upward-ramp probability pi_t^up in [0, 1] given a high-volatility state.
    quality_score : np.ndarray
        Non-negative observation credibility score g_t^Q >= 0.
    p_builtin_ref : np.ndarray | None
        Optional built-in residual reference forecast p_ref in [0, 1] for the composite guardrail
        benchmark in Section 2.4; defaults to p_anchor when no built-in correction exists.
    """

    sample_row: np.ndarray
    p_current: np.ndarray
    p_anchor: np.ndarray
    q_risk: np.ndarray
    pi_up: np.ndarray
    quality_score: np.ndarray
    p_builtin_ref: np.ndarray | None = None

    def to_dataframe(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "sample_row": np.asarray(self.sample_row, dtype=int),
            "p_current": np.asarray(self.p_current, dtype=float),
            "p_anchor": np.asarray(self.p_anchor, dtype=float),
            "q_risk": np.asarray(self.q_risk, dtype=float),
            "pi_up": np.asarray(self.pi_up, dtype=float),
            "quality_score": np.asarray(self.quality_score, dtype=float),
            "p_builtin_ref": np.asarray(
                self.p_anchor if self.p_builtin_ref is None else self.p_builtin_ref,
                dtype=float,
            ),
        })
        validate_anchor_state_frame(df)
        return df


def validate_anchor_state_frame(frame: pd.DataFrame) -> None:
    """Enforce physical range invariants and block any realized future label leakage during online inference."""
    leaked = FORBIDDEN_FUTURE_COLUMNS.intersection(frame.columns)
    if leaked:
        raise ValueError(f"Online anchor state frame must not contain realized future columns: {sorted(leaked)}")
    missing = [c for c in REQUIRED_ANCHOR_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required Plane-II anchor columns: {missing}")

    arr = frame[list(REQUIRED_ANCHOR_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values detected in Plane-II anchor outputs.")

    for bounded_col in ("p_current", "p_anchor", "q_risk", "pi_up"):
        vals = frame[bounded_col].to_numpy(dtype=float)
        if ((vals < -1e-7) | (vals > 1.0 + 1e-7)).any():
            raise ValueError(f"Anchor state column '{bounded_col}' violates unit interval [0, 1].")

    if (frame["quality_score"].to_numpy(dtype=float) < -1e-9).any():
        raise ValueError("Observation quality_score g_t^Q must be non-negative.")
