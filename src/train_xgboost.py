from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .hybrid_model import LagResidualExtraTreesRegressor
from .data_collect import load_or_create_dataset
from .evaluate import regression_metrics
from .preprocess import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, build_preprocessor

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


@dataclass
class TrainingArtifacts:
    pipeline: Any
    metrics: dict
    backend: str
    dataset: pd.DataFrame
    categorical_columns: list[str]
    numeric_columns: list[str]
    feature_columns: list[str]


def _build_regressor(config: dict):
    if HAS_XGBOOST:
        params = config["model"]["xgboost_params"].copy()
        model = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            **params,
        )
        return model, "xgboost", "preprocessed"
    return GradientBoostingRegressor(random_state=config["project"]["seed"]), "gradient_boosting", "preprocessed"


def build_model_pipeline(config: dict) -> tuple[Any, str]:
    strategy = config["model"].get("strategy", "lag_residual_extra_trees")
    if strategy == "lag_residual_extra_trees":
        strategy_config = config["model"].get("lag_residual_extra_trees", {})
        predictor = LagResidualExtraTreesRegressor(
            lag_feature=strategy_config.get("lag_feature", "lag_1"),
            holdout_column=strategy_config.get("holdout_column", "month"),
            alpha_step=float(strategy_config.get("alpha_step", 0.05)),
            validation_fraction=float(strategy_config.get("validation_fraction", 0.25)),
            n_estimators=int(strategy_config.get("n_estimators", 320)),
            min_samples_leaf=int(strategy_config.get("min_samples_leaf", 1)),
            random_state=config["project"]["seed"],
        )
        return predictor, "lag_residual_extra_trees"
    if strategy == "linear_regression":
        return Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", LinearRegression())]), "linear_regression"
    if strategy == "extra_trees":
        model = ExtraTreesRegressor(
            n_estimators=int(config["model"].get("extra_trees_params", {}).get("n_estimators", 320)),
            min_samples_leaf=int(config["model"].get("extra_trees_params", {}).get("min_samples_leaf", 1)),
            random_state=config["project"]["seed"],
            n_jobs=1,
        )
        return Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)]), "extra_trees"
    regressor, backend, mode = _build_regressor(config)
    if mode == "preprocessed":
        return Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", regressor)]), backend
    return regressor, backend


def train_model(config: dict, dataset: pd.DataFrame | None = None) -> TrainingArtifacts:
    dataset = dataset.copy() if dataset is not None else load_or_create_dataset(config)
    target_column = config["model"]["target_column"]
    feature_columns = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
    X = dataset[feature_columns]
    y = dataset[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["model"]["test_size"],
        random_state=config["project"]["seed"],
    )

    pipeline, backend = build_model_pipeline(config)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metrics = regression_metrics(y_test, y_pred)
    fitted_feature_columns = list(getattr(pipeline, "feature_columns_", feature_columns))
    categorical_columns = [column for column in CATEGORICAL_COLUMNS if column in fitted_feature_columns]
    numeric_columns = [column for column in fitted_feature_columns if column not in categorical_columns]

    return TrainingArtifacts(
        pipeline=pipeline,
        metrics=metrics,
        backend=backend,
        dataset=dataset,
        categorical_columns=categorical_columns,
        numeric_columns=numeric_columns,
        feature_columns=fitted_feature_columns,
    )


def predict_demand(artifacts: TrainingArtifacts, inference_frame: pd.DataFrame) -> dict:
    predicted_value = float(artifacts.pipeline.predict(inference_frame)[0])
    return {"predicted_demand_index": predicted_value}
