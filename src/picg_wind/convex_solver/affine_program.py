"""Plane IV: Scenario-constrained affine convex reduction & 3-tier zero-degradation fallback (Eqs. 14-17)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from picg_wind.correction.cascaded_gate import (
    DIRECTION_MODES,
    build_affine_basis_matrix,
    calibrate_candidate_amplitude,
)
from picg_wind.scenarios.quantile_regimes import QuantileScenarioThresholds, assign_operational_scenarios


@dataclass(frozen=True)
class GuardrailConfig:
    """Multi-period composite benchmark guardrail specification (Sections 2.4 & 2.5)."""

    eta_grid: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)
    kappa_grid: tuple[float, ...] = (0.75, 1.00, 1.25, 1.50, 2.00)
    direction_modes: tuple[str, ...] = DIRECTION_MODES
    d_max: float = 0.12
    scenario_weights: dict[str, float] = field(default_factory=lambda: {
        "Overall": 0.30,
        "Normal": 0.20,
        "HighVolatility": 0.25,
        "ExtremeRamp": 0.25,
    })
    mse_fraction: float = 0.75
    eps_floor: float = 1e-8
    min_subperiod_samples: int = 20
    n_subperiods: int = 2
    normal_min_gain: float = 0.005
    ramp_direction_max_deg: float = 0.0025
    enable_normal_guard: bool = True
    enable_direction_guard: bool = True
    temporal_fallback_if_infeasible: bool = True
    slsqp_maxiter: int = 150
    slsqp_ftol: float = 1e-9
    feasibility_rel_tol: float = -1e-6


@dataclass(frozen=True)
class ConvexCalibrationResult:
    """Selected discrete configuration, optimal 4D weights, and 3-tier governance status."""

    eta: float
    kappa: float
    direction_mode: str
    weights: np.ndarray
    objective_value: float
    feasible: bool
    governance_tier: str
    grid_records: list[dict[str, Any]]


def _build_guardrail_specs(
    p_anchor: np.ndarray,
    p_builtin_ref: np.ndarray,
    p_true: np.ndarray,
    Z: np.ndarray,
    scenarios: dict[str, np.ndarray],
    cfg: GuardrailConfig,
) -> list[tuple[np.ndarray, np.ndarray, str, float]]:
    """Construct affine MSE/MAE upper-bound specifications (e_A,s, Z_s, kind, L_upper) across all check periods."""
    n = len(p_true)
    periods = [np.arange(n)]
    if cfg.n_subperiods >= 2:
        periods.extend(np.array_split(np.arange(n), cfg.n_subperiods))

    refs = [p_anchor, p_builtin_ref]
    specs: list[tuple[np.ndarray, np.ndarray, str, float]] = []

    for idx_arr in periods:
        period_flag = np.zeros(n, dtype=bool)
        period_flag[idx_arr] = True
        for sc_name in ("Overall", "Normal", "HighVolatility-Up", "HighVolatility-Down"):
            if sc_name == "Normal" and not cfg.enable_normal_guard:
                continue
            if sc_name.startswith("HighVolatility-") and not cfg.enable_direction_guard:
                continue
            mask = period_flag & scenarios[sc_name]
            if int(mask.sum()) < cfg.min_subperiod_samples:
                continue

            if sc_name == "Overall":
                rel_margin = 0.0
            elif sc_name == "Normal":
                rel_margin = -cfg.normal_min_gain
            else:
                rel_margin = cfg.ramp_direction_max_deg

            e_anc_sub = p_anchor[mask] - p_true[mask]
            z_sub = Z[mask]

            # 1. Convex quadratic MSE guardrail (squared transform of RMSE upper bound, Section 2.5)
            ref_mse_min = min(float(np.mean((r[mask] - p_true[mask]) ** 2)) for r in refs)
            mse_limit = ref_mse_min * ((1.0 + rel_margin) ** 2)
            specs.append((e_anc_sub, z_sub, "mse", mse_limit))

            # 2. Piecewise-linear convex MAE guardrail
            ref_mae_min = min(float(np.mean(np.abs(r[mask] - p_true[mask]))) for r in refs)
            mae_limit = ref_mae_min * (1.0 + rel_margin)
            specs.append((e_anc_sub, z_sub, "mae", mae_limit))
    return specs


def _make_objective_fn(
    p_anchor: np.ndarray,
    p_true: np.ndarray,
    Z: np.ndarray,
    scenarios: dict[str, np.ndarray],
    cfg: GuardrailConfig,
):
    """Build Eq. (14) normalized composite objective J(w) under Eq. (17) affine parameterization."""
    terms = []
    mae_frac = 1.0 - cfg.mse_fraction
    for sc_name, lam in cfg.scenario_weights.items():
        m = scenarios[sc_name]
        if int(m.sum()) == 0:
            continue
        e_a = p_anchor[m] - p_true[m]
        z_s = Z[m]
        denom_mse = max(float(np.mean(e_a * e_a)), cfg.eps_floor)
        denom_mae = max(float(np.mean(np.abs(e_a))), cfg.eps_floor)
        terms.append((float(lam), e_a, z_s, denom_mse, denom_mae))

    def objective(w: np.ndarray) -> float:
        total = 0.0
        for lam, e_a, z_s, d_mse, d_mae in terms:
            res = e_a + z_s @ w
            mse_val = float(np.mean(res * res))
            mae_val = float(np.mean(np.abs(res)))
            total += lam * (cfg.mse_fraction * (mse_val / d_mse) + mae_frac * (mae_val / d_mae))
        return total

    return objective


def solve_inner_convex_weights(
    p_anchor: np.ndarray,
    p_builtin_ref: np.ndarray,
    p_true: np.ndarray,
    Z: np.ndarray,
    scenarios: dict[str, np.ndarray],
    cfg: GuardrailConfig | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Solve the strictly convex inner 4D weight program over [0, 1]^4 (Section 2.5, Eqs. 14-17)."""
    cfg = GuardrailConfig() if cfg is None else cfg
    specs = _build_guardrail_specs(p_anchor, p_builtin_ref, p_true, Z, scenarios, cfg)
    obj_fn = _make_objective_fn(p_anchor, p_true, Z, scenarios, cfg)

    constraints = []
    for e_sub, z_sub, kind, lim in specs:
        def _c_fun(w: np.ndarray, e_s=e_sub, z_s=z_sub, kd=kind, l_up=lim) -> float:
            r = e_s + z_s @ w
            val = float(np.mean(r * r)) if kd == "mse" else float(np.mean(np.abs(r)))
            return (l_up - val) / max(l_up, cfg.eps_floor)
        constraints.append({"type": "ineq", "fun": _c_fun})

    candidates: list[tuple[float, np.ndarray]] = []
    for init_val in (0.0, 0.25, 1.0):
        w0 = np.full(4, init_val, dtype=float)
        res = minimize(
            obj_fn,
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 4,
            constraints=constraints,
            options={"maxiter": cfg.slsqp_maxiter, "ftol": cfg.slsqp_ftol},
        )
        w_sol = np.clip(res.x, 0.0, 1.0)
        # Strict post-solve multi-period guardrail verification
        if all(c["fun"](w_sol) >= cfg.feasibility_rel_tol for c in constraints):
            candidates.append((obj_fn(w_sol), w_sol))

    if not candidates:
        w_zero = np.zeros(4, dtype=float)
        return w_zero, obj_fn(w_zero), False

    best_obj, best_w = min(candidates, key=lambda item: item[0])
    return best_w, float(best_obj), True


def verify_with_interior_point_solver(
    p_anchor: np.ndarray,
    p_builtin_ref: np.ndarray,
    p_true: np.ndarray,
    Z: np.ndarray,
    scenarios: dict[str, np.ndarray],
    cfg: GuardrailConfig | None = None,
) -> dict[str, Any]:
    """Optional independent CLARABEL interior-point solver cross-check (Section 3.1)."""
    import cvxpy as cp

    cfg = GuardrailConfig() if cfg is None else cfg
    specs = _build_guardrail_specs(p_anchor, p_builtin_ref, p_true, Z, scenarios, cfg)
    w_var = cp.Variable(4)
    cons = [w_var >= 0.0, w_var <= 1.0]

    for e_sub, z_sub, kind, lim in specs:
        res_expr = e_sub + z_sub @ w_var
        n_s = len(e_sub)
        if kind == "mse":
            cons.append(cp.sum_squares(res_expr) / n_s <= lim)
        else:
            cons.append(cp.norm1(res_expr) / n_s <= lim)

    mae_frac = 1.0 - cfg.mse_fraction
    obj_expr = 0
    for sc_name, lam in cfg.scenario_weights.items():
        m = scenarios[sc_name]
        if int(m.sum()) == 0:
            continue
        e_a = p_anchor[m] - p_true[m]
        z_s = Z[m]
        n_m = len(e_a)
        d_mse = max(float(np.mean(e_a * e_a)), cfg.eps_floor)
        d_mae = max(float(np.mean(np.abs(e_a))), cfg.eps_floor)
        r_m = e_a + z_s @ w_var
        obj_expr += float(lam) * (
            cfg.mse_fraction * (cp.sum_squares(r_m) / (n_m * d_mse))
            + mae_frac * (cp.norm1(r_m) / (n_m * d_mae))
        )

    prob = cp.Problem(cp.Minimize(obj_expr), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w_var.value is not None:
        return {
            "feasible": True,
            "status": prob.status,
            "objective": float(prob.value),
            "weights": np.clip(np.asarray(w_var.value, dtype=float), 0.0, 1.0),
        }
    return {"feasible": False, "status": prob.status, "objective": np.nan, "weights": np.zeros(4, dtype=float)}


def select_parameters_via_convex_program(
    val_anchor_frame: pd.DataFrame,
    p_true_val: np.ndarray,
    c_temporal_val: np.ndarray,
    c_physical_val: np.ndarray,
    thresholds: QuantileScenarioThresholds,
    cfg: GuardrailConfig | None = None,
    use_second_half_only: bool = True,
) -> ConvexCalibrationResult:
    """Nested outer grid enumeration + inner convex optimization with 3-tier zero-degradation fallback."""
    cfg = GuardrailConfig() if cfg is None else cfg
    cut = len(val_anchor_frame) // 2 if use_second_half_only else 0

    sub_frame = val_anchor_frame.iloc[cut:].reset_index(drop=True)
    y_cal = np.asarray(p_true_val[cut:], dtype=float)
    c_t_cal = np.asarray(c_temporal_val[cut:], dtype=float)
    c_p_cal = np.asarray(c_physical_val[cut:], dtype=float)

    p_cur = sub_frame["p_current"].to_numpy(dtype=float)
    p_anc = sub_frame["p_anchor"].to_numpy(dtype=float)
    p_ref = (
        sub_frame["p_builtin_ref"].to_numpy(dtype=float)
        if "p_builtin_ref" in sub_frame
        else p_anc
    )
    scenarios = assign_operational_scenarios(p_cur, y_cal, thresholds)

    records: list[dict[str, Any]] = []
    best_tuple: tuple[float, float, float, str, np.ndarray] | None = None

    def _enumerate_eta_grid(eta_values: tuple[float, ...]) -> None:
        nonlocal best_tuple
        for eta in eta_values:
            c_eta = c_t_cal + float(eta) * (c_p_cal - c_t_cal)
            for kappa in cfg.kappa_grid:
                c_kap = calibrate_candidate_amplitude(p_cur, c_eta, kappa=kappa)
                for mode in cfg.direction_modes:
                    Z = build_affine_basis_matrix(sub_frame, c_kap, mode=mode, d_max=cfg.d_max)
                    w_opt, obj_val, is_feas = solve_inner_convex_weights(
                        p_anc, p_ref, y_cal, Z, scenarios, cfg=cfg
                    )
                    records.append({
                        "eta": float(eta),
                        "kappa": float(kappa),
                        "direction_mode": mode,
                        "objective": float(obj_val),
                        "feasible": bool(is_feas),
                        "weights": w_opt.tolist(),
                    })
                    if is_feas and (best_tuple is None or obj_val < best_tuple[0]):
                        best_tuple = (float(obj_val), float(eta), float(kappa), mode, w_opt)

    # Tier 1: Search positive physical-increment configurations (eta > 0)
    _enumerate_eta_grid(cfg.eta_grid)
    if best_tuple is not None:
        obj, eta, kap, mode, w = best_tuple
        return ConvexCalibrationResult(
            eta=eta,
            kappa=kap,
            direction_mode=mode,
            weights=w,
            objective_value=obj,
            feasible=True,
            governance_tier="TIER1_PHYSICAL_INCREMENT_OPTIMAL",
            grid_records=records,
        )

    # Tier 2: Degenerate to pure temporal counterfactual baseline (eta = 0)
    if cfg.temporal_fallback_if_infeasible and 0.0 not in cfg.eta_grid:
        _enumerate_eta_grid((0.0,))
        if best_tuple is not None:
            obj, eta, kap, mode, w = best_tuple
            return ConvexCalibrationResult(
                eta=eta,
                kappa=kap,
                direction_mode=mode,
                weights=w,
                objective_value=obj,
                feasible=True,
                governance_tier="TIER2_PURE_TEMPORAL_FALLBACK",
                grid_records=records,
            )

    # Tier 3: Empty convex feasible set -> automatic zero-weight return to frozen anchor p_A
    return ConvexCalibrationResult(
        eta=0.0,
        kappa=1.0,
        direction_mode="CorrectionDirection",
        weights=np.zeros(4, dtype=float),
        objective_value=1.0,
        feasible=False,
        governance_tier="TIER3_ZERO_WEIGHT_ANCHOR_FALLBACK",
        grid_records=records,
    )
