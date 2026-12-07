"""Non-anticipative causal G1-G6 boundary-layer feature & credibility mask builder (Section 1.1 & Table 1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from picg_wind.features.schema import (
    CALENDAR_PHASE_FEATURES,
    G1_POWER_FEATURES,
    G2_INFLOW_FEATURES,
    G3_SHEAR_FEATURES,
    G4_DIRECTION_FEATURES,
    G5_ENERGY_FEATURES,
    G6_TURBULENCE_FEATURES,
    PHYSICAL_SUBSPACES,
    SUBSPACE_INPUT_CHANNELS,
)


def detect_causal_sensor_freeze(series: pd.Series, freeze_steps: int = 16, tol: float = 1e-8) -> pd.Series:
    """Sequential causal constant-value detector.

    Flags `True` starting ONLY at the `freeze_steps`-th consecutive identical sample,
    never backdating earlier timestamps (strictly causal at t).
    """
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    frozen = np.zeros(len(vals), dtype=bool)
    run_len = 1
    for i in range(1, len(vals)):
        if np.isfinite(vals[i]) and np.isfinite(vals[i - 1]) and abs(vals[i] - vals[i - 1]) <= tol:
            run_len += 1
        else:
            run_len = 1
        if run_len >= freeze_steps:
            frozen[i] = True
    return pd.Series(frozen, index=series.index, dtype=bool)


def circular_angle_diff_deg(angle_a: pd.Series, angle_b: pd.Series) -> pd.Series:
    """Shortest signed circular difference in degrees within [-180, 180]."""
    rad = np.deg2rad(angle_a - angle_b)
    return pd.Series(np.degrees(np.arctan2(np.sin(rad), np.cos(rad))), index=angle_a.index)


@dataclass
class CausalFeatureScaler:
    """Train-only median imputation and mean-std standardization (Section 1.1)."""

    medians: dict[str, float]
    means: dict[str, float]
    scales: dict[str, float]
    fit_rows: int

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: list[str], train_mask: pd.Series | np.ndarray) -> "CausalFeatureScaler":
        sub = df.loc[train_mask, columns]
        medians: dict[str, float] = {}
        means: dict[str, float] = {}
        scales: dict[str, float] = {}
        for col in columns:
            s = pd.to_numeric(sub[col], errors="coerce")
            med = float(s.median(skipna=True)) if s.notna().any() else 0.0
            filled = s.fillna(med)
            mu = float(filled.mean()) if len(filled) else 0.0
            sd = float(filled.std(ddof=0)) if len(filled) else 1.0
            medians[col] = med
            means[col] = mu
            scales[col] = sd if np.isfinite(sd) and sd > 1e-8 else 1.0
        return cls(medians=medians, means=means, scales=scales, fit_rows=int(np.sum(train_mask)))

    def transform(self, df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        out = df.copy()
        for col in columns:
            vals = pd.to_numeric(out[col], errors="coerce").fillna(self.medians[col])
            out[col] = (vals - self.means[col]) / self.scales[col]
        return out


def build_causal_feature_frame(
    raw_df: pd.DataFrame,
    capacity_mw: float,
    hub_height_m: float | None = 85.0,
    ref_height_m: float = 50.0,
    ref_level_tag: str = "50",
    extra_ws_levels: tuple[str, ...] = ("10", "30"),
    rolling_steps: tuple[int, int] = (4, 8),
    min_valid_ws: float = 0.5,
    max_power_pu: float = 1.05,
    freeze_steps: int = 16,
    train_mask: np.ndarray | pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct causal G1-G6 features and binary credibility masks at each timestamp t.

    Strictly forbids look-ahead (`shift(-k)`, centered rolling, or target interpolation).
    """
    if not isinstance(raw_df.index, pd.DatetimeIndex):
        raise ValueError("raw_df must be indexed by a chronological DatetimeIndex.")
    df = raw_df.copy()

    # 0. Non-interpolated per-unit active power target/input series
    p_raw = pd.to_numeric(df["Power_MW"], errors="coerce") / float(capacity_mw)
    p_clean = p_raw.where(p_raw <= max_power_pu)  # > 1.05 p.u. marked missing (NaN), never interpolated
    p_clean = p_clean.clip(lower=0.0)
    df["Power_Norm"] = p_clean

    # 1. Sensor-level causal credibility masks
    ws_tags = (*extra_ws_levels, ref_level_tag, "Hub")
    for tag in ws_tags:
        col = f"WS_{tag}"
        if col in df:
            s = pd.to_numeric(df[col], errors="coerce")
            frz = detect_causal_sensor_freeze(s, freeze_steps=freeze_steps)
            v_mask = (s.notna() & s.ge(0.0) & ~frz).astype("int8")
        else:
            v_mask = pd.Series(0, index=df.index, dtype="int8")
        alias = "Ref" if tag == ref_level_tag else tag
        df[f"valid_WS_{alias}"] = v_mask

    for tag in (ref_level_tag, "Hub"):
        col = f"WD_{tag}"
        alias = "Ref" if tag == ref_level_tag else tag
        if col in df:
            s = pd.to_numeric(df[col], errors="coerce")
            frz = detect_causal_sensor_freeze(s, freeze_steps=freeze_steps)
            df[f"valid_WD_{alias}"] = (s.notna() & s.between(0.0, 360.0) & ~frz).astype("int8")
        else:
            df[f"valid_WD_{alias}"] = pd.Series(0, index=df.index, dtype="int8")

    for col, mask_name, lo, hi in (
        ("Temperature_C", "valid_Temperature", -80.0, 80.0),
        ("Pressure_hPa", "valid_Pressure", 500.0, 1150.0),
        ("Humidity", "valid_Humidity", 0.0, 100.0),
    ):
        if col in df:
            s = pd.to_numeric(df[col], errors="coerce")
            frz = detect_causal_sensor_freeze(s, freeze_steps=freeze_steps)
            df[mask_name] = (s.notna() & s.between(lo, hi) & ~frz).astype("int8")
        else:
            df[mask_name] = pd.Series(0, index=df.index, dtype="int8")

    # 2. Subspace G1: Output inertia & calendar phase
    short_w, mid_w = rolling_steps
    g1 = pd.DataFrame(index=df.index)
    g1["Power_Norm"] = p_clean
    for lag in (1, 2, 4):
        g1[f"Lag_{lag}"] = p_clean.shift(lag)
    dp = p_clean.diff()
    g1["Power_Change"] = dp
    g1["Power_ChangeAbs"] = dp.abs()
    g1["Power_RollMean_Short"] = p_clean.rolling(short_w, min_periods=short_w).mean()
    g1["Power_RollStd_Short"] = p_clean.rolling(short_w, min_periods=short_w).std(ddof=0)
    g1["Power_RollMean_Mid"] = p_clean.rolling(mid_w, min_periods=mid_w).mean()
    g1["Power_RollStd_Mid"] = p_clean.rolling(mid_w, min_periods=mid_w).std(ddof=0)

    hr = df.index.hour + df.index.minute / 60.0
    mo = df.index.month - 1.0
    g1["Hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    g1["Hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    g1["Month_sin"] = np.sin(2.0 * np.pi * mo / 12.0)
    g1["Month_cos"] = np.cos(2.0 * np.pi * mo / 12.0)

    # 3. Subspace G2: Horizontal advection inflow
    v_hub_ok = df["valid_WS_Hub"].astype(bool)
    v_ref_ok = df["valid_WS_Ref"].astype(bool)
    d_hub_ok = df["valid_WD_Hub"].astype(bool)
    d_ref_ok = df["valid_WD_Ref"].astype(bool)

    ws_hub = pd.to_numeric(df.get("WS_Hub"), errors="coerce").where(v_hub_ok)
    ws_ref = pd.to_numeric(df.get(f"WS_{ref_level_tag}"), errors="coerce").where(v_ref_ok)
    wd_hub = pd.to_numeric(df.get("WD_Hub"), errors="coerce").where(d_hub_ok)
    wd_ref = pd.to_numeric(df.get(f"WD_{ref_level_tag}"), errors="coerce").where(d_ref_ok)

    g2 = pd.DataFrame({
        "WS_Hub": ws_hub,
        "WS_Ref": ws_ref,
        "sin_WD_Hub": np.sin(np.deg2rad(wd_hub)),
        "cos_WD_Hub": np.cos(np.deg2rad(wd_hub)),
        "sin_WD_Ref": np.sin(np.deg2rad(wd_ref)),
        "cos_WD_Ref": np.cos(np.deg2rad(wd_ref)),
    }, index=df.index)
    valid_g2 = v_hub_ok | v_ref_ok

    # 4. Subspace G3: Vertical wind-shear structure with calm-wind floor v_min
    above_floor = ws_hub.ge(min_valid_ws) & ws_ref.ge(min_valid_ws)
    safe_hub = ws_hub.where(above_floor)
    safe_ref = ws_ref.where(above_floor)
    log_ratio = np.log(safe_hub / safe_ref)
    if hub_height_m is not None and hub_height_m > ref_height_m:
        alpha = log_ratio / np.log(float(hub_height_m) / float(ref_height_m))
        proxy = alpha
        shear_mode = "exact_log_shear_exponent"
    else:
        alpha = pd.Series(np.nan, index=df.index, dtype=float)
        proxy = log_ratio
        shear_mode = "dimensionless_log_speed_ratio_proxy"

    g3 = pd.DataFrame({
        "Alpha_Ref_Hub": alpha,
        "WS_Hub_Ref_Diff": ws_hub - ws_ref,
        "WS_Hub_Ref_Ratio": safe_hub / safe_ref,
        "Vertical_Structure_Proxy": proxy,
    }, index=df.index)
    valid_g3 = v_hub_ok & v_ref_ok

    # 5. Subspace G4: Vertical & temporal circular directional shear
    wd_diff = circular_angle_diff_deg(wd_ref, wd_hub)
    wd_turn = circular_angle_diff_deg(wd_hub, wd_hub.shift(1))
    g4 = pd.DataFrame({
        "WD_Diff_Ref_Hub": wd_diff,
        "WD_Diff_Ref_Hub_Abs": wd_diff.abs(),
        "Hub_WD_Change": wd_turn,
        "Hub_WD_ChangeAbs": wd_turn.abs(),
    }, index=df.index)
    valid_g4 = d_hub_ok & d_ref_ok

    # 6. Subspace G5: Aerodynamic kinetic energy flux (0.5 * rho * v^3)
    t_ok = df["valid_Temperature"].astype(bool)
    p_ok = df["valid_Pressure"].astype(bool)
    h_ok = df["valid_Humidity"].astype(bool)
    temp_c = pd.to_numeric(df.get("Temperature_C"), errors="coerce").where(t_ok)
    press_pa = pd.to_numeric(df.get("Pressure_hPa"), errors="coerce").where(p_ok) * 100.0
    rh_frac = pd.to_numeric(df.get("Humidity"), errors="coerce").where(h_ok) / 100.0
    temp_k = temp_c + 273.15

    # Magnus saturation vapor pressure (Pa) & wet/dry ideal-gas air density (kg/m^3)
    e_sat = 611.2 * np.exp(17.67 * temp_c / (temp_c + 243.5))
    e_vap = rh_frac * e_sat
    r_d, r_v = 287.058, 461.495
    rho_wet = (press_pa - e_vap) / (r_d * temp_k) + e_vap / (r_v * temp_k)
    rho_dry = press_pa / (r_d * temp_k)

    wet_ok = t_ok & p_ok & h_ok
    dry_ok = (~wet_ok) & t_ok & p_ok
    rho = rho_wet.where(wet_ok, rho_dry.where(dry_ok))

    wpd_hub = 0.5 * rho * (ws_hub ** 3)
    wpd_ref = 0.5 * rho * (ws_ref ** 3)
    wpd_chg = wpd_hub.diff()
    g5 = pd.DataFrame({
        "Air_Density": rho,
        "WPD_Hub": wpd_hub,
        "WPD_Hub_Change": wpd_chg,
        "WPD_Hub_ChangeAbs": wpd_chg.abs(),
        "WPD_Ref": wpd_ref,
        "WPD_Hub_Ref_Diff": wpd_hub - wpd_ref,
        "rho_mode_wet": wet_ok.astype(float),
        "rho_mode_dry": dry_ok.astype(float),
    }, index=df.index)
    valid_g5 = (wet_ok | dry_ok) & (v_hub_ok | v_ref_ok)

    # 7. Subspace G6: Inflow turbulent fluctuation & multi-height spatial dispersion
    ws_chg = ws_hub.diff()
    std_s = ws_hub.rolling(short_w, min_periods=short_w).std(ddof=0)
    mean_s = ws_hub.rolling(short_w, min_periods=short_w).mean()
    std_m = ws_hub.rolling(mid_w, min_periods=mid_w).std(ddof=0)
    mean_m = ws_hub.rolling(mid_w, min_periods=mid_w).mean()

    height_cols = []
    for tag in extra_ws_levels:
        if f"WS_{tag}" in df:
            height_cols.append(pd.to_numeric(df[f"WS_{tag}"], errors="coerce").where(df[f"valid_WS_{tag}"].astype(bool)))
    height_cols.extend([ws_ref, ws_hub])
    h_mat = pd.concat(height_cols, axis=1)
    valid_cnt = h_mat.notna().sum(axis=1)
    mh_std = h_mat.std(axis=1, ddof=0).where(valid_cnt >= 2)
    mh_rng = (h_mat.max(axis=1) - h_mat.min(axis=1)).where(valid_cnt >= 2)

    g6 = pd.DataFrame({
        "WS_Hub_Change": ws_chg,
        "WS_Hub_ChangeAbs": ws_chg.abs(),
        "WS_Hub_RollStd_Short": std_s,
        "WS_Hub_RollStd_Mid": std_m,
        "WS_Hub_CV_Short": std_s / mean_s.abs().clip(lower=min_valid_ws),
        "WS_Hub_CV_Mid": std_m / mean_m.abs().clip(lower=min_valid_ws),
        "MultiHeight_WS_Std": mh_std,
        "MultiHeight_WS_Range": mh_rng,
    }, index=df.index)
    valid_g6 = v_hub_ok | (valid_cnt >= 2)

    for g_name, g_mask in zip(PHYSICAL_SUBSPACES, (valid_g2, valid_g3, valid_g4, valid_g5, valid_g6)):
        df[f"valid_{g_name}"] = g_mask.fillna(False).astype("int8")

    numeric_df = pd.concat([g1, g2, g3, g4, g5, g6], axis=1)
    numeric_cols = list(numeric_df.columns)
    out = pd.concat([df, numeric_df, numeric_df.add_suffix("_raw")], axis=1)
    out = out.loc[:, ~out.columns.duplicated(keep="last")]

    if train_mask is None:
        n_tr = max(1, int(len(out) * 0.70))
        tr_mask = np.zeros(len(out), dtype=bool)
        tr_mask[:n_tr] = True
    else:
        tr_mask = np.asarray(train_mask, dtype=bool)

    scaler = CausalFeatureScaler.fit(out, numeric_cols, tr_mask)
    out = scaler.transform(out, numeric_cols)

    all_encoder_channels = []
    for ch_spec in SUBSPACE_INPUT_CHANNELS.values():
        all_encoder_channels.extend(ch_spec["numeric"])
        all_encoder_channels.extend(ch_spec["masks"])

    metadata = {
        "capacity_mw": float(capacity_mw),
        "shear_mode": shear_mode,
        "numeric_features": numeric_cols,
        "encoder_channels": all_encoder_channels,
        "n_numeric_channels": len(numeric_cols),
        "n_mask_channels": len(all_encoder_channels) - len(numeric_cols),
        "n_total_channels": len(all_encoder_channels),
        "group_features": {
            "G1": G1_POWER_FEATURES,
            "Time": CALENDAR_PHASE_FEATURES,
            "G2": G2_INFLOW_FEATURES,
            "G3": G3_SHEAR_FEATURES,
            "G4": G4_DIRECTION_FEATURES,
            "G5": G5_ENERGY_FEATURES,
            "G6": G6_TURBULENCE_FEATURES,
        },
        "scaler": {
            "medians": scaler.medians,
            "means": scaler.means,
            "scales": scaler.scales,
            "fit_rows": scaler.fit_rows,
        },
    }
    return out, metadata
