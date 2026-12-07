"""Plane III Front-End: Isomorphic counterfactual twin-tree isolation (Section 2.2, Eqs. 2-5)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from picg_wind.features.schema import PHYSICAL_SUBSPACES, SUBSPACE_INPUT_CHANNELS


def build_multiscale_origin_features(
    feature_frame: pd.DataFrame,
    sample_rows: np.ndarray,
    metadata: dict[str, Any],
    include_physical: bool = True,
    multiscale_steps: tuple[int, ...] = (2, 4, 8, 24),
) -> pd.DataFrame:
    """Construct controlled nested feature matrices at forecast origin t (Section 2.2).

    The temporal reference tree receives ONLY G1 historical output & calendar features plus trailing
    multi-scale innovations and dispersions. The physical perception tree shares the exact same G1
    columns and incrementally appends G2-G6 boundary-layer features, their multi-scale evolutions,
    and binary credibility masks.
    """
    rows = np.asarray(sample_rows, dtype=int)
    max_span = max(multiscale_steps) if multiscale_steps else 1
    if len(rows) == 0 or rows.min() < max_span - 1:
        raise ValueError(f"All sample_rows must be >= {max_span - 1} for causal trailing windows.")

    g1_cols = metadata["group_features"]["G1"] + metadata["group_features"]["Time"]
    base_cols = list(g1_cols)
    mask_cols: list[str] = []
    if include_physical:
        for g in PHYSICAL_SUBSPACES:
            base_cols.extend(metadata["group_features"][g])
            mask_cols.extend(SUBSPACE_INPUT_CHANNELS[g]["masks"])
        mask_cols.extend(SUBSPACE_INPUT_CHANNELS["GroupMasks"]["masks"])
        mask_cols = list(dict.fromkeys(mask_cols))

    origin_df = feature_frame[base_cols + mask_cols].iloc[rows].reset_index(drop=True).copy()

    if multiscale_steps:
        scale_targets = ["Power_Norm"]
        if include_physical:
            for g in PHYSICAL_SUBSPACES:
                scale_targets.extend(metadata["group_features"][g])
        scale_targets = list(dict.fromkeys(scale_targets))
        arr = feature_frame[scale_targets].to_numpy(dtype=float)

        extra: dict[str, np.ndarray] = {}
        for span in multiscale_steps:
            idx_win = rows[:, None] - np.arange(span)[None, :]
            win_vals = arr[idx_win]
            win_mean = win_vals.mean(axis=1)
            win_std = win_vals.std(axis=1, ddof=0)
            for j, col_name in enumerate(scale_targets):
                extra[f"innov_{span}_{col_name}"] = arr[rows, j] - win_mean[:, j]
                extra[f"disp_{span}_{col_name}"] = win_std[:, j]
        origin_df = pd.concat([origin_df, pd.DataFrame(extra)], axis=1)

    if not np.isfinite(origin_df.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found in forecast-origin tree features.")
    return origin_df


@dataclass
class CounterfactualTwinTrees:
    """Structurally matched temporal and physical gradient-boosted regression trees (Eqs. 2-5)."""

    learning_rate: float = 0.045
    max_leaf_nodes: int = 31
    max_iter: int = 350
    min_samples_leaf: int = 100
    l2_regularization: float = 10.0
    multiscale_steps: tuple[int, ...] = (2, 4, 8, 24)
    random_state: int = 42

    temporal_tree_: HistGradientBoostingRegressor | None = None
    physical_tree_: HistGradientBoostingRegressor | None = None
    temporal_columns_: list[str] | None = None
    physical_columns_: list[str] | None = None

    def _new_matched_tree(self) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            max_iter=self.max_iter,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            early_stopping=False,
            random_state=self.random_state,
        )

    def fit(
        self,
        feature_frame: pd.DataFrame,
        metadata: dict[str, Any],
        train_rows: np.ndarray,
        p_current_train: np.ndarray,
        p_next_train: np.ndarray,
    ) -> "CounterfactualTwinTrees":
        """Fit both matched trees on identical next-step power differentials Delta p_t = p_{t+1} - p_t."""
        target_diff = np.asarray(p_next_train, dtype=float) - np.asarray(p_current_train, dtype=float)
        x_temp = build_multiscale_origin_features(
            feature_frame, train_rows, metadata, include_physical=False, multiscale_steps=self.multiscale_steps
        )
        x_phys = build_multiscale_origin_features(
            feature_frame, train_rows, metadata, include_physical=True, multiscale_steps=self.multiscale_steps
        )

        t_tree = self._new_matched_tree()
        p_tree = self._new_matched_tree()
        t_tree.fit(x_temp, target_diff)
        p_tree.fit(x_phys, target_diff)

        self.temporal_tree_ = t_tree
        self.physical_tree_ = p_tree
        self.temporal_columns_ = list(x_temp.columns)
        self.physical_columns_ = list(x_phys.columns)
        return self

    def predict_candidates(
        self,
        feature_frame: pd.DataFrame,
        metadata: dict[str, Any],
        sample_rows: np.ndarray,
        p_current: np.ndarray,
        eta: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Compute c_t^T (Eq. 2), c_t^P (Eq. 3), I_phys (Eq. 4), and fused c_t^eta (Eq. 5)."""
        if self.temporal_tree_ is None or self.physical_tree_ is None:
            raise RuntimeError("CounterfactualTwinTrees must be fitted before calling predict_candidates.")
        if not (0.0 - 1e-9 <= eta <= 1.0 + 1e-9):
            raise ValueError(f"Fusion coefficient eta must lie in [0, 1], got {eta}.")

        x_temp = build_multiscale_origin_features(
            feature_frame, sample_rows, metadata, include_physical=False, multiscale_steps=self.multiscale_steps
        )
        x_phys = build_multiscale_origin_features(
            feature_frame, sample_rows, metadata, include_physical=True, multiscale_steps=self.multiscale_steps
        )
        if list(x_temp.columns) != self.temporal_columns_ or list(x_phys.columns) != self.physical_columns_:
            raise ValueError("Feature column schema mismatch between training and inference.")

        p_cur = np.asarray(p_current, dtype=float)
        dp_temp = self.temporal_tree_.predict(x_temp)
        dp_phys = self.physical_tree_.predict(x_phys)

        c_temp = np.clip(p_cur + dp_temp, 0.0, 1.0)      # Eq. (2)
        c_phys = np.clip(p_cur + dp_phys, 0.0, 1.0)      # Eq. (3)
        i_phys = c_phys - c_temp                         # Eq. (4): Orthogonal common-mode cancellation
        c_eta = c_temp + float(eta) * i_phys             # Eq. (5)
        return {
            "delta_p_temporal": dp_temp,
            "delta_p_physical": dp_phys,
            "c_temporal": c_temp,
            "c_physical": c_phys,
            "i_phys": i_phys,
            "c_eta": c_eta,
        }
