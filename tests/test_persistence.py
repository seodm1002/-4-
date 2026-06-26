from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from joblib import load


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import load_config
from src.data_collect import load_or_create_dataset
from src.persistence import persist_model_artifacts, persist_snapshot_outputs
from src.train_xgboost import train_model


def test_persistence_outputs():
    output_root = ROOT_DIR / "tests" / "_tmp_outputs"
    if output_root.exists():
        shutil.rmtree(output_root)

    ranking_payload = {
        "region": "Gangwon",
        "month": "2026-01",
        "predicted_demand_index": 91.2,
        "blind_spot_score": 18.4,
    }
    import pandas as pd

    ranking = pd.DataFrame(
        [
            {"region": "Gangwon", "blind_spot_score": 18.4},
            {"region": "Jeonnam", "blind_spot_score": 16.2},
        ]
    )
    paths = persist_snapshot_outputs(ranking_payload, ranking, output_root=output_root)
    assert Path(paths["latest_snapshot"]).exists()
    assert Path(paths["ranking"]).exists()
    snapshot = json.loads(Path(paths["latest_snapshot"]).read_text(encoding="utf-8"))
    assert snapshot["region"] == "Gangwon"

    config = load_config()
    dataset = load_or_create_dataset(config)
    artifacts = train_model(config, dataset)
    model_paths = persist_model_artifacts(artifacts, output_root=output_root)
    assert Path(model_paths["latest_model"]).exists()
    bundle = load(model_paths["latest_model"])
    assert bundle["backend"] in {
        "lag_residual_extra_trees",
        "extra_trees",
        "xgboost",
        "gradient_boosting",
        "linear_regression",
    }

    shutil.rmtree(output_root)
