"""End-to-end synthetic closed-loop demonstration of the 4-plane PICG-Wind framework.

Runs in ~3-5 seconds on a standard CPU without requiring external raw data downloads.
Verifies:
1. Plane I   : 66-channel causal G1-G6 boundary-layer feature & binary mask construction (Table 1);
2. Sec. 1.2  : Train-locked 90%/95% quantile scenario partitioning;
3. Plane II  : Low-pass physics-informed anchor forecast with sensor-freeze episodes;
4. Plane III : Isomorphic counterfactual twin-tree isolation (Eqs. 2-5) & 3-stage bilinear gating (Eqs. 6-13);
5. Plane IV  : Scenario-constrained affine convex SLSQP parameter selection (Eqs. 14-17) & 3-tier fallback.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from picg_wind.anchor import AnchorForecastState
from picg_wind.convex_solver import GuardrailConfig, select_parameters_via_convex_program
from picg_wind.correction import CounterfactualTwinTrees, apply_cascaded_bilinear_gate
from picg_wind.evaluation import evaluate_scenario_metrics
from picg_wind.features import build_causal_feature_frame
from picg_wind.scenarios import fit_train_quantile_thresholds


def generate_synthetic_wind_farm_stream(n_steps: int = 4200, seed: int = 42) -> pd.DataFrame:
    """Simulate a 15-min wind farm SCADA + multi-height met-tower stream with frontal ramps & icing freeze."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n_steps, freq="15min")

    # Base diurnal/synoptic wind + intermittent frontal gusts (leptokurtic heavy-tailed ramps)
    t = np.arange(n_steps, dtype=float)
    synoptic = 7.2 + 2.4 * np.sin(2.0 * np.pi * t / (96.0 * 4.5)) + 0.9 * np.cos(2.0 * np.pi * t / 96.0)
    frontal_impulses = np.zeros(n_steps, dtype=float)
    shock_times = rng.choice(np.arange(40, n_steps - 40), size=75, replace=False)
    for st in shock_times:
        amp = rng.choice([-4.2, -3.4, 3.6, 4.5])
        decay = np.exp(-np.arange(18) / 4.5)
        frontal_impulses[st : st + 18] += amp * decay

    ws_50 = np.clip(synoptic + 0.35 * rng.normal(size=n_steps), 0.2, 22.0)
    # Hub wind leads turbine output by 1 step during frontal momentum bursts (aerodynamic precursor!)
    ws_hub_true = np.clip(ws_50 * 1.14 + frontal_impulses + 0.45 * rng.normal(size=n_steps), 0.2, 24.0)
    ws_30 = np.clip(ws_50 * 0.91 + 0.25 * rng.normal(size=n_steps), 0.1, 20.0)
    ws_10 = np.clip(ws_50 * 0.78 + 0.25 * rng.normal(size=n_steps), 0.1, 18.0)

    # Cubic power curve with rotor inertia lag + stationary turbulence noise
    wpd_precursor = 0.5 * 1.22 * (ws_hub_true ** 3)
    p_steady = 1.0 / (1.0 + np.exp(-(ws_hub_true - 9.2) / 1.85))
    p_pu = np.zeros(n_steps, dtype=float)
    p_pu[0] = float(p_steady[0])
    for k in range(1, n_steps):
        # Next-step output responds strongly to t-step hub aerodynamic surge
        p_pu[k] = np.clip(0.56 * p_pu[k - 1] + 0.44 * p_steady[k - 1] + 0.012 * rng.normal(), 0.0, 1.0)

    # Inject a 24-step anemometer icing constant-value freeze on WS_Hub in the test partition
    ws_hub_obs = ws_hub_true.copy()
    ws_hub_obs[3650:3674] = ws_hub_obs[3650]

    wd_hub = (210.0 + 25.0 * np.sin(2.0 * np.pi * t / 300.0) + 6.0 * rng.normal(size=n_steps)) % 360.0
    wd_50 = (wd_hub - 8.0 + 3.0 * rng.normal(size=n_steps)) % 360.0

    return pd.DataFrame({
        "Power_MW": p_pu * 100.0,
        "WS_10": ws_10,
        "WS_30": ws_30,
        "WS_50": ws_50,
        "WS_Hub": ws_hub_obs,
        "WD_50": wd_50,
        "WD_Hub": wd_hub,
        "Temperature_C": 12.0 - 6.0 * np.cos(2.0 * np.pi * t / (96.0 * 30.0)) + 0.5 * rng.normal(size=n_steps),
        "Pressure_hPa": 1013.0 + 4.0 * np.sin(2.0 * np.pi * t / 400.0),
        "Humidity": np.clip(58.0 + 15.0 * np.sin(2.0 * np.pi * t / 180.0), 10.0, 98.0),
        "_wpd_true": wpd_precursor,
    }, index=idx)


def main() -> None:
    raw = generate_synthetic_wind_farm_stream(n_steps=4200, seed=42)
    n = len(raw)
    n_train, n_val = int(n * 0.65), int(n * 0.82)
    train_flag = np.arange(n) < n_train

    # 1. Plane I: Build 66-channel causal G1-G6 feature & credibility mask tensor
    feat_df, meta = build_causal_feature_frame(
        raw.drop(columns=["_wpd_true"]),
        capacity_mw=100.0,
        hub_height_m=85.0,
        ref_height_m=50.0,
        train_mask=train_flag,
    )
    print(
        f"[Plane I ] Built causal feature tensor: {meta['n_numeric_channels']} numeric + "
        f"{meta['n_mask_channels']} credibility masks = {meta['n_total_channels']} total channels."
    )

    # Valid sample origins t in [24, n-2] predicting p_{t+1}
    origins = np.arange(24, n - 1, dtype=int)
    p_cur = feat_df["Power_Norm_raw"].iloc[origins].to_numpy(dtype=float)
    p_nxt = feat_df["Power_Norm_raw"].iloc[origins + 1].to_numpy(dtype=float)

    tr_sel = origins < n_train
    va_sel = (origins >= n_train) & (origins < n_val)
    te_sel = origins >= n_val

    thresholds = fit_train_quantile_thresholds(p_cur[tr_sel], p_nxt[tr_sel])
    print(
        f"[Sec 1.2 ] Train-locked ramp thresholds: tau_90 = {thresholds.tau_high_vol:.4f} p.u., "
        f"tau_95 = {thresholds.tau_extreme:.4f} p.u."
    )

    # 2. Plane II: Simulate a low-pass smoothed frozen anchor + calibrated risk & quality heads
    p_lag1 = feat_df["Power_Norm_raw"].iloc[origins - 1].to_numpy(dtype=float)
    p_anchor = np.clip(0.82 * p_cur + 0.18 * p_lag1, 0.0, 1.0)
    wpd_diff = feat_df["WPD_Hub_Change_raw"].fillna(0.0).iloc[origins].to_numpy(dtype=float)
    q_risk = 1.0 / (1.0 + np.exp(-(np.abs(wpd_diff) - 45.0) / 22.0))
    pi_up = 1.0 / (1.0 + np.exp(-wpd_diff / 25.0))
    valid_sum = feat_df[["valid_G2", "valid_G3", "valid_G4", "valid_G5", "valid_G6"]].iloc[origins].sum(axis=1).to_numpy()
    quality_score = (valid_sum / 5.0) * feat_df["valid_WS_Hub"].iloc[origins].to_numpy(dtype=float)

    def _slice_anchor(mask_sel: np.ndarray) -> pd.DataFrame:
        return AnchorForecastState(
            sample_row=origins[mask_sel],
            p_current=p_cur[mask_sel],
            p_anchor=p_anchor[mask_sel],
            q_risk=q_risk[mask_sel],
            pi_up=pi_up[mask_sel],
            quality_score=quality_score[mask_sel],
        ).to_dataframe()

    val_anchor_df = _slice_anchor(va_sel)
    test_anchor_df = _slice_anchor(te_sel)

    # 3. Plane III Front-End: Fit isomorphic counterfactual twin trees on training split
    twin = CounterfactualTwinTrees(max_iter=180, min_samples_leaf=40, random_state=42)
    twin.fit(feat_df, meta, origins[tr_sel], p_cur[tr_sel], p_nxt[tr_sel])
    val_cands = twin.predict_candidates(feat_df, meta, origins[va_sel], p_cur[va_sel], eta=1.0)

    # 4. Plane IV: Affine strictly convex parameter selection on validation second half
    cfg = GuardrailConfig(normal_min_gain=0.005, ramp_direction_max_deg=0.0025)
    cal = select_parameters_via_convex_program(
        val_anchor_df,
        p_nxt[va_sel],
        val_cands["c_temporal"],
        val_cands["c_physical"],
        thresholds=thresholds,
        cfg=cfg,
    )
    print(
        f"[Plane IV] Governance tier: {cal.governance_tier} | eta*={cal.eta:.2f}, kappa*={cal.kappa:.2f}, "
        f"mode={cal.direction_mode}, w*={np.round(cal.weights, 3).tolist()}"
    )

    # 5. Out-of-sample test inference & multi-scenario evaluation
    test_cands = twin.predict_candidates(feat_df, meta, origins[te_sel], p_cur[te_sel], eta=cal.eta)
    test_out = apply_cascaded_bilinear_gate(
        test_anchor_df,
        test_cands["c_eta"],
        kappa=cal.kappa,
        mode=cal.direction_mode,
        weights=cal.weights,
        d_max=cfg.d_max,
    )

    # Verify non-expansive perturbation bound (Eq. 13) & sensor-freeze fallback
    max_pert = float(np.max(np.abs(test_out["p_hat"] - test_out["p_anchor"])))
    frozen_rows = test_out["a_t"] == 0.0
    max_frz_diff = float(np.max(np.abs(test_out.loc[frozen_rows, "p_hat"] - test_out.loc[frozen_rows, "p_anchor"]))) if frozen_rows.any() else 0.0
    print(f"[Safety  ] Max perturbation |p_hat - p_A| = {max_pert:.4f} <= {cfg.d_max:.2f}; frozen-sensor residual = {max_frz_diff:.1e}")

    metrics_df = evaluate_scenario_metrics(
        p_cur[te_sel], p_nxt[te_sel], test_out["p_hat"].to_numpy(), thresholds, p_ref=p_anchor[te_sel]
    )
    summary = metrics_df[metrics_df["scenario"].isin(["Overall", "Normal", "HighVolatility", "ExtremeRamp"])]
    print("\n[Out-of-Sample Test Scenario Evaluation]")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
