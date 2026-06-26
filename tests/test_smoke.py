from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import load_config
from src.data_collect import build_inference_frame, load_or_create_dataset
from src.features import ranked_blind_spots
from src.train_xgboost import predict_demand, train_model


def test_topoculture_smoke():
    config = load_config()
    dataset = load_or_create_dataset(config)

    assert not dataset.empty
    assert {"Seoul", "Busan", "Gangwon", "Jeju"}.issubset(set(dataset["region"]))
    assert {"official_event_count", "official_facility_count", "official_library_count"}.issubset(set(dataset.columns))

    artifacts = train_model(config, dataset)
    assert artifacts.backend in {"lag_residual_extra_trees", "extra_trees", "xgboost", "gradient_boosting", "linear_regression"}
    inference = build_inference_frame(
        config,
        region="Jeonnam",
        month="2026-02",
        weekend_intensity=0.88,
        tourism_boost=0.03,
        audience_focus="시니어",
    )
    result = predict_demand(artifacts, inference)
    assert result["predicted_demand_index"] > 0

    ranking = ranked_blind_spots(
        config,
        artifacts,
        month="2026-02",
        weekend_intensity=0.88,
        tourism_boost=0.03,
        audience_focus="시니어",
    )
    assert not ranking.empty
    assert {"region", "predicted_demand_index", "blind_spot_score"}.issubset(ranking.columns)
