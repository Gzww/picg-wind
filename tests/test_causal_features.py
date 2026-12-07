"""Unit tests verifying Table 1 channel dimensionality and strict t-causal no-lookahead filtration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from picg_wind.features import (
    build_causal_feature_frame,
    detect_causal_sensor_freeze,
    feature_dictionary_dataframe,
)


def _toy_raw_frame(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    idx = pd.date_range("2020-05-01", periods=n, freq="15min")
    return pd.DataFrame({
        "Power_MW": np.clip(40.0 + 20.0 * np.sin(np.linspace(0, 8, n)) + rng.normal(0, 3, n), 0.0, 95.0),
        "WS_10": rng.uniform(3.0, 9.0, n),
        "WS_30": rng.uniform(4.0, 10.0, n),
        "WS_50": rng.uniform(5.0, 12.0, n),
        "WS_Hub": rng.uniform(6.0, 14.0, n),
        "WD_50": rng.uniform(0.0, 360.0, n),
        "WD_Hub": rng.uniform(0.0, 360.0, n),
        "Temperature_C": rng.uniform(5.0, 25.0, n),
        "Pressure_hPa": rng.uniform(995.0, 1020.0, n),
        "Humidity": rng.uniform(30.0, 85.0, n),
    }, index=idx)


def test_table1_66_channel_accounting() -> None:
    df_dict = feature_dictionary_dataframe()
    assert int(df_dict["numeric_channels"].sum()) == 44
    assert int(df_dict["mask_channels"].sum()) == 22
    assert int(df_dict["total_channels"].sum()) == 66
    assert int(df_dict.loc[df_dict["subspace"] == "G1", "total_channels"].iloc[0]) == 14


def test_sequential_freeze_detector_never_backdates() -> None:
    s = pd.Series([7.0] * 15 + [7.0, 7.0, 8.5])
    flags = detect_causal_sensor_freeze(s, freeze_steps=16)
    # First 15 identical points must remain False; only point 16 (index 15) and 17 (index 16) become True
    assert not flags.iloc[:15].any()
    assert bool(flags.iloc[15]) is True
    assert bool(flags.iloc[16]) is True
    assert bool(flags.iloc[17]) is False


def test_strict_causal_no_future_leakage() -> None:
    raw_a = _toy_raw_frame(120)
    raw_b = raw_a.copy()
    cutoff_t = 80
    train_mask = np.arange(120) < 60

    # Corrupt all future observations strictly after cutoff_t (t+1 .. T)
    raw_b.iloc[cutoff_t + 1 :, :] = 999.0
    raw_b.loc[raw_b.index[cutoff_t + 1 :], "Power_MW"] = 0.5

    feat_a, meta = build_causal_feature_frame(raw_a, capacity_mw=100.0, train_mask=train_mask)
    feat_b, _ = build_causal_feature_frame(raw_b, capacity_mw=100.0, train_mask=train_mask)

    cols = meta["encoder_channels"]
    np.testing.assert_allclose(
        feat_a[cols].iloc[: cutoff_t + 1].to_numpy(dtype=float),
        feat_b[cols].iloc[: cutoff_t + 1].to_numpy(dtype=float),
        atol=1e-12,
    )
