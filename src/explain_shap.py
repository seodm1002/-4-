from __future__ import annotations

import numpy as np
import pandas as pd

from .train_xgboost import TrainingArtifacts

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


def _feature_names(artifacts: TrainingArtifacts) -> list[str]:
    preprocessor = artifacts.pipeline.named_steps["preprocessor"]
    categorical_names = preprocessor.named_transformers_["categorical"].get_feature_names_out(
        artifacts.categorical_columns
    )
    return categorical_names.tolist() + artifacts.numeric_columns


def global_feature_importance(artifacts: TrainingArtifacts, max_features: int = 10) -> pd.DataFrame:
    if hasattr(artifacts.pipeline, "global_feature_importance"):
        return artifacts.pipeline.global_feature_importance(top_n=max_features)
    model = artifacts.pipeline.named_steps["model"]
    importances = getattr(model, "feature_importances_", None)
    if importances is None and hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float))
    if importances is None:
        return pd.DataFrame(columns=["feature", "importance"])
    frame = pd.DataFrame({"feature": _feature_names(artifacts), "importance": importances})
    return frame.sort_values("importance", ascending=False).head(max_features).reset_index(drop=True)


def local_feature_explanation(
    artifacts: TrainingArtifacts,
    inference_frame: pd.DataFrame,
    max_features: int = 6,
) -> pd.DataFrame:
    if hasattr(artifacts.pipeline, "local_feature_explanation"):
        return artifacts.pipeline.local_feature_explanation(inference_frame, top_n=max_features)
    preprocessor = artifacts.pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(inference_frame)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    feature_names = _feature_names(artifacts)

    if HAS_SHAP and artifacts.backend == "xgboost":
        try:
            explainer = shap.TreeExplainer(artifacts.pipeline.named_steps["model"])
            values = explainer(pd.DataFrame(transformed, columns=feature_names)).values[0]
            frame = pd.DataFrame(
                {
                    "feature": feature_names,
                    "contribution": np.abs(values),
                    "signed_contribution": values,
                    "method": "tree_shap",
                }
            )
            return frame.sort_values("contribution", ascending=False).head(max_features).reset_index(drop=True)
        except Exception:
            pass
    elif hasattr(artifacts.pipeline.named_steps["model"], "coef_"):
        coefficients = np.asarray(artifacts.pipeline.named_steps["model"].coef_, dtype=float)
        values = np.asarray(transformed)[0] * coefficients
        frame = pd.DataFrame(
            {
                "feature": feature_names,
                "contribution": np.abs(values),
                "signed_contribution": values,
                "method": "linear_coefficients",
            }
        )
        return frame.sort_values("contribution", ascending=False).head(max_features).reset_index(drop=True)

    importance = global_feature_importance(artifacts, max_features=100)
    if importance.empty:
        return importance
    mapped = dict(zip(importance["feature"], importance["importance"]))
    row = transformed[0]
    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "contribution": [abs(float(value)) * float(mapped.get(name, 0.0)) for name, value in zip(feature_names, row)],
            "method": "feature_importance_proxy",
        }
    )
    return frame.sort_values("contribution", ascending=False).head(max_features).reset_index(drop=True)
