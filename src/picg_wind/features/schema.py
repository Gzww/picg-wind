"""Formal G1-G6 causal boundary-layer feature subspace schema (Section 1.1 & Table 1)."""
from __future__ import annotations

import pandas as pd

G1_POWER_FEATURES = [
    "Power_Norm",
    "Lag_1",
    "Lag_2",
    "Lag_4",
    "Power_Change",
    "Power_ChangeAbs",
    "Power_RollMean_Short",
    "Power_RollStd_Short",
    "Power_RollMean_Mid",
    "Power_RollStd_Mid",
]

CALENDAR_PHASE_FEATURES = [
    "Hour_sin",
    "Hour_cos",
    "Month_sin",
    "Month_cos",
]

# Pure temporal autoregressive baseline subspace (14 channels under standard instantiation)
G1_TEMPORAL_FEATURES = G1_POWER_FEATURES + CALENDAR_PHASE_FEATURES

G2_INFLOW_FEATURES = [
    "WS_Hub",
    "WS_Ref",
    "sin_WD_Hub",
    "cos_WD_Hub",
    "sin_WD_Ref",
    "cos_WD_Ref",
]

G3_SHEAR_FEATURES = [
    "Alpha_Ref_Hub",
    "WS_Hub_Ref_Diff",
    "WS_Hub_Ref_Ratio",
    "Vertical_Structure_Proxy",
]

G4_DIRECTION_FEATURES = [
    "WD_Diff_Ref_Hub",
    "WD_Diff_Ref_Hub_Abs",
    "Hub_WD_Change",
    "Hub_WD_ChangeAbs",
]

G5_ENERGY_FEATURES = [
    "Air_Density",
    "WPD_Hub",
    "WPD_Hub_Change",
    "WPD_Hub_ChangeAbs",
    "WPD_Ref",
    "WPD_Hub_Ref_Diff",
    "rho_mode_wet",
    "rho_mode_dry",
]

G6_TURBULENCE_FEATURES = [
    "WS_Hub_Change",
    "WS_Hub_ChangeAbs",
    "WS_Hub_RollStd_Short",
    "WS_Hub_RollStd_Mid",
    "WS_Hub_CV_Short",
    "WS_Hub_CV_Mid",
    "MultiHeight_WS_Std",
    "MultiHeight_WS_Range",
]

PHYSICAL_SUBSPACES = ("G2", "G3", "G4", "G5", "G6")
GROUP_VALID_MASKS = [f"valid_{g}" for g in PHYSICAL_SUBSPACES]

# Canonical encoder input channel allocation (44 numeric + 22 binary credibility masks = 66 channels for 4-level mast)
SUBSPACE_INPUT_CHANNELS: dict[str, dict[str, list[str]]] = {
    "G1": {
        "numeric": G1_TEMPORAL_FEATURES,
        "masks": [],
    },
    "G2": {
        "numeric": G2_INFLOW_FEATURES,
        "masks": ["valid_WS_Hub", "valid_WS_Ref", "valid_WD_Hub", "valid_WD_Ref"],
    },
    "G3": {
        "numeric": G3_SHEAR_FEATURES,
        "masks": ["valid_WS_Hub", "valid_WS_Ref"],
    },
    "G4": {
        "numeric": G4_DIRECTION_FEATURES,
        "masks": ["valid_WD_Hub", "valid_WD_Ref"],
    },
    "G5": {
        "numeric": G5_ENERGY_FEATURES,
        "masks": ["valid_WS_Hub", "valid_WS_Ref", "valid_Temperature", "valid_Pressure", "valid_Humidity"],
    },
    "G6": {
        "numeric": G6_TURBULENCE_FEATURES,
        "masks": ["valid_WS_10", "valid_WS_30", "valid_WS_Ref", "valid_WS_Hub"],
    },
    "GroupMasks": {
        "numeric": [],
        "masks": GROUP_VALID_MASKS,
    },
}

FEATURE_SUBSPACE_SPECS = [
    ("G1", "Output inertia & calendar phase", "Present/lagged p.u. power, backward step difference & magnitude, multi-scale trailing mean/std, diurnal & annual sin/cos phase", "Complete L-step causal power window; pure temporal baseline"),
    ("G2", "Horizontal advection inflow", "Hub-level & reference-level horizontal wind speeds, dual-level circular sin/cos wind direction encodings", "Eliminates 0/360 deg discontinuity; paired dual-level WS/WD validity masks"),
    ("G3", "Vertical wind-shear structure", "Hub-reference wind speed difference, ratio, log wind-shear exponent, and dimensionless log-ratio proxy", "Calm-wind v_min floor prevents ratio singularity; paired dual-level WS masks"),
    ("G4", "Directional veer & turning", "Dual-level circular direction difference & magnitude, hub-level trailing circular turning angle & magnitude", "atan2 circular difference avoids boundary jump; paired dual-level WD masks"),
    ("G5", "Aerodynamic energy flux", "Thermodynamic wet/dry air density & mode flags, dual-level wind power density 0.5*rho*v^3, hub step difference/abs & vertical difference", "Automatic dry-air fallback when humidity is missing; paired T/P/RH/WS masks"),
    ("G6", "Inflow turbulent fluctuation", "Hub wind speed step difference & magnitude, multi-scale trailing std & coefficient of variation, multi-height spatial std & range", "Mean floor prevents calm-wind CV explosion; paired multi-height WS masks"),
    ("GroupMasks", "Subspace observability vector", "Binary subspace availability indicators valid_G2..valid_G6 at forecast origin t", "Appended to encoder channels to isolate local sensor outages and icing freezes"),
]


def feature_dictionary_dataframe() -> pd.DataFrame:
    """Return Table 1 summary DataFrame with exact channel counts."""
    records = []
    for key, phys_dim, num_desc, mask_desc in FEATURE_SUBSPACE_SPECS:
        ch = SUBSPACE_INPUT_CHANNELS[key]
        n_num = len(ch["numeric"])
        n_msk = len(ch["masks"])
        records.append({
            "subspace": key,
            "physical_dimension": phys_dim,
            "causal_numeric_construction": num_desc,
            "singularity_guard_and_masks": mask_desc,
            "numeric_channels": n_num,
            "mask_channels": n_msk,
            "total_channels": n_num + n_msk,
        })
    return pd.DataFrame(records)
