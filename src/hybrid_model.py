from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


@dataclass
class BlendDiagnostics:
    alpha: float
    validation_mode: str
    validation_rmse: float
    weighted_score: float
    score_breakdown: dict[str, float]


class LagResidualExtraTreesRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        *,
        lag_feature: str = "lag_1",
        holdout_column: str = "month",
        alpha_step: float = 0.05,
        validation_fraction: float = 0.25,
        n_estimators: int = 320,
        min_samples_leaf: int = 1,
        random_state: int = 42,
    ) -> None:
        self.lag_feature = lag_feature
        self.holdout_column = holdout_column
        self.alpha_step = alpha_step
        self.validation_fraction = validation_fraction
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _input_feature_columns(self, frame: pd.DataFrame) -> list[str]:
        return [column for column in frame.columns if column != "region"]

    @staticmethod
    def _augment_features(frame: pd.DataFrame) -> pd.DataFrame:
        augmented = frame.copy()
        lag_1 = augmented["lag_1"].to_numpy(dtype=float)
        lag_2 = augmented["lag_2"].to_numpy(dtype=float)
        lag_3 = augmented["lag_3"].to_numpy(dtype=float)
        rolling_mean = np.maximum(augmented["rolling_mean_3"].to_numpy(dtype=float), 1e-6)
        facility_supply = np.maximum(augmented["facility_supply_index"].to_numpy(dtype=float), 1e-6)

        augmented["trend_12"] = lag_1 - lag_2
        augmented["trend_23"] = lag_2 - lag_3
        augmented["volatility_ratio"] = augmented["rolling_std_3"].to_numpy(dtype=float) / rolling_mean
        augmented["supply_pressure"] = augmented["cultural_event_supply"].to_numpy(dtype=float) / facility_supply
        augmented["late_gap_x_vuln"] = (
            augmented["late_culture_gap"].to_numpy(dtype=float)
            * augmented["vulnerable_population_index"].to_numpy(dtype=float)
        )
        return augmented

    def _fit_residual_model(self, train_frame: pd.DataFrame, train_target: pd.Series) -> ExtraTreesRegressor:
        model = ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=1,
        )
        features = self._augment_features(train_frame[self.input_feature_columns_]).drop(
            columns=[self.lag_feature],
            errors="ignore",
        )
        residual_target = train_target.to_numpy(dtype=float) - train_frame[self.lag_feature].to_numpy(dtype=float)
        model.fit(features, residual_target)
        return model

    def _predict_with_model(
        self,
        model: ExtraTreesRegressor,
        frame: pd.DataFrame,
        blend_alpha: float,
    ) -> np.ndarray:
        features = self._augment_features(frame[self.input_feature_columns_]).drop(
            columns=[self.lag_feature],
            errors="ignore",
        )
        residual_pred = np.asarray(model.predict(features), dtype=float)
        lag_pred = frame[self.lag_feature].to_numpy(dtype=float)
        return lag_pred + (1.0 - blend_alpha) * residual_pred

    def _time_holdout_block(self, frame: pd.DataFrame, target: pd.Series) -> dict | None:
        if self.holdout_column not in frame.columns:
            return None
        unique_values = sorted(pd.Series(frame[self.holdout_column]).dropna().astype(str).unique().tolist())
        if len(unique_values) <= 1:
            return None
        holdout_value = unique_values[-1]
        train_mask = frame[self.holdout_column].astype(str) < holdout_value
        valid_mask = frame[self.holdout_column].astype(str) == holdout_value
        if int(train_mask.sum()) == 0 or int(valid_mask.sum()) == 0:
            return None
        train_frame = frame.loc[train_mask].reset_index(drop=True)
        valid_frame = frame.loc[valid_mask].reset_index(drop=True)
        train_target = target.loc[train_mask].reset_index(drop=True)
        valid_target = target.loc[valid_mask].reset_index(drop=True)
        model = self._fit_residual_model(train_frame, train_target)
        return {
            "label": f"time_holdout:{holdout_value}",
            "weight": 0.4,
            "folds": [{"y_true": valid_target.to_numpy(dtype=float), "model": model, "frame": valid_frame}],
        }

    def _random_holdout_block(self, frame: pd.DataFrame, target: pd.Series) -> dict:
        train_frame, valid_frame, train_target, valid_target = train_test_split(
            frame,
            target,
            test_size=self.validation_fraction,
            random_state=self.random_state,
        )
        model = self._fit_residual_model(train_frame.reset_index(drop=True), train_target.reset_index(drop=True))
        return {
            "label": "random_holdout",
            "weight": 0.2,
            "folds": [
                {
                    "y_true": valid_target.reset_index(drop=True).to_numpy(dtype=float),
                    "model": model,
                    "frame": valid_frame.reset_index(drop=True),
                }
            ],
        }

    def _region_holdout_block(self, frame: pd.DataFrame, target: pd.Series) -> dict | None:
        if "region" not in frame.columns or frame["region"].nunique() <= 1:
            return None
        folds: list[dict[str, object]] = []
        for region in sorted(frame["region"].dropna().unique().tolist()):
            train_mask = frame["region"] != region
            valid_mask = frame["region"] == region
            train_frame = frame.loc[train_mask].reset_index(drop=True)
            valid_frame = frame.loc[valid_mask].reset_index(drop=True)
            train_target = target.loc[train_mask].reset_index(drop=True)
            valid_target = target.loc[valid_mask].reset_index(drop=True)
            if train_frame.empty or valid_frame.empty:
                continue
            model = self._fit_residual_model(train_frame, train_target)
            folds.append(
                {
                    "y_true": valid_target.to_numpy(dtype=float),
                    "model": model,
                    "frame": valid_frame,
                }
            )
        if not folds:
            return None
        return {"label": "region_holdout", "weight": 0.4, "folds": folds}

    def _collect_validation_blocks(self, frame: pd.DataFrame, target: pd.Series) -> list[dict]:
        blocks: list[dict] = []
        time_block = self._time_holdout_block(frame, target)
        if time_block is not None:
            blocks.append(time_block)
        blocks.append(self._random_holdout_block(frame, target))
        region_block = self._region_holdout_block(frame, target)
        if region_block is not None:
            blocks.append(region_block)
        return blocks

    @staticmethod
    def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(mean_squared_error(y_true, y_pred) ** 0.5)

    def _alpha_grid(self) -> np.ndarray:
        steps = max(int(round(1.0 / max(self.alpha_step, 1e-6))), 1)
        return np.linspace(0.0, 1.0, steps + 1)

    def _select_alpha(self, validation_blocks: list[dict]) -> tuple[float, float, dict[str, float]]:
        best_alpha = 0.0
        best_weighted_score = float("inf")
        best_breakdown: dict[str, float] = {}

        for alpha in self._alpha_grid():
            weighted_score = 0.0
            breakdown: dict[str, float] = {}
            for block in validation_blocks:
                fold_rmses: list[float] = []
                for fold in block["folds"]:
                    blended_pred = self._predict_with_model(fold["model"], fold["frame"], alpha)
                    fold_rmses.append(self._rmse(fold["y_true"], blended_pred))
                rmse = float(np.mean(fold_rmses))
                breakdown[block["label"]] = rmse
                weighted_score += float(block["weight"]) * rmse
            if weighted_score < best_weighted_score:
                best_alpha = float(alpha)
                best_weighted_score = float(weighted_score)
                best_breakdown = breakdown

        return best_alpha, best_weighted_score, best_breakdown

    def fit(self, X, y):
        frame = pd.DataFrame(X).reset_index(drop=True)
        target = pd.Series(y).reset_index(drop=True)
        self.input_feature_columns_ = self._input_feature_columns(frame)
        self.feature_columns_ = list(self._augment_features(frame[self.input_feature_columns_]).columns)

        validation_blocks = self._collect_validation_blocks(frame, target)
        best_alpha, best_weighted_score, best_breakdown = self._select_alpha(validation_blocks)

        self.residual_model_ = self._fit_residual_model(frame, target)
        self.alpha_ = best_alpha
        self.diagnostics_ = BlendDiagnostics(
            alpha=best_alpha,
            validation_mode="weighted[random+time+region]",
            validation_rmse=float(next(iter(best_breakdown.values()))) if best_breakdown else best_weighted_score,
            weighted_score=best_weighted_score,
            score_breakdown=best_breakdown,
        )
        return self

    def predict(self, X):
        frame = pd.DataFrame(X).reset_index(drop=True)
        return self._predict_with_model(self.residual_model_, frame, self.alpha_)

    def export_metadata(self) -> dict[str, float | str | dict[str, float]]:
        return {
            "alpha": float(getattr(self, "alpha_", 0.0)),
            "validation_mode": getattr(getattr(self, "diagnostics_", None), "validation_mode", ""),
            "validation_rmse": float(getattr(getattr(self, "diagnostics_", None), "validation_rmse", 0.0)),
            "weighted_score": float(getattr(getattr(self, "diagnostics_", None), "weighted_score", 0.0)),
            "score_breakdown": getattr(getattr(self, "diagnostics_", None), "score_breakdown", {}),
            "n_estimators": int(self.n_estimators),
            "min_samples_leaf": int(self.min_samples_leaf),
        }

    def global_feature_importance(self, top_n: int = 12) -> pd.DataFrame:
        feature_names = [column for column in self.feature_columns_ if column != self.lag_feature]
        importances = np.asarray(getattr(self.residual_model_, "feature_importances_", np.zeros(len(feature_names))), dtype=float)
        frame = pd.DataFrame({"feature": feature_names, "importance": importances * (1.0 - self.alpha_)})
        lag_row = pd.DataFrame([{"feature": f"baseline::{self.lag_feature}", "importance": max(self.alpha_, 0.1)}])
        frame = pd.concat([frame, lag_row], ignore_index=True)
        return frame.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    def local_feature_explanation(self, frame: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
        sample = pd.DataFrame(frame).reset_index(drop=True)
        features = self._augment_features(sample[self.input_feature_columns_]).drop(
            columns=[self.lag_feature],
            errors="ignore",
        )
        feature_names = list(features.columns)
        importances = np.asarray(getattr(self.residual_model_, "feature_importances_", np.ones(len(feature_names))), dtype=float)
        impacts = features.iloc[0].to_numpy(dtype=float) * importances * (1.0 - self.alpha_)
        explanation = pd.DataFrame(
            {
                "feature": feature_names,
                "impact": impacts,
                "abs_impact": np.abs(impacts),
            }
        )
        lag_value = float(sample.iloc[0][self.lag_feature])
        lag_frame = pd.DataFrame(
            [{"feature": f"baseline::{self.lag_feature}", "impact": lag_value, "abs_impact": abs(lag_value)}]
        )
        explanation = pd.concat([explanation, lag_frame], ignore_index=True)
        return explanation.sort_values("abs_impact", ascending=False).head(top_n).reset_index(drop=True)
