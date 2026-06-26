from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from joblib import dump

from .utils import ensure_parent, project_path


def persist_snapshot_outputs(
    snapshot: dict[str, Any],
    ranking: pd.DataFrame,
    *,
    portfolio: pd.DataFrame | None = None,
    frontier: pd.DataFrame | None = None,
    output_root: str | Path | None = None,
) -> dict[str, str]:
    root = Path(output_root) if output_root else project_path("outputs")
    reports_dir = root / "reports"
    latest_snapshot_path = reports_dir / "latest_snapshot.json"
    ranking_path = reports_dir / "region_ranking.csv"
    portfolio_path = reports_dir / "program_portfolio.csv"
    frontier_path = reports_dir / "program_frontier.csv"
    ensure_parent(latest_snapshot_path)

    payload = {**snapshot, "saved_at": datetime.now().isoformat(timespec="seconds")}
    latest_snapshot_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    ranking.to_csv(ranking_path, index=False, encoding="utf-8-sig")
    saved_paths = {"latest_snapshot": str(latest_snapshot_path), "ranking": str(ranking_path)}
    if portfolio is not None:
        portfolio.to_csv(portfolio_path, index=False, encoding="utf-8-sig")
        saved_paths["portfolio"] = str(portfolio_path)
    if frontier is not None:
        frontier.to_csv(frontier_path, index=False, encoding="utf-8-sig")
        saved_paths["frontier"] = str(frontier_path)
    return saved_paths


def persist_model_artifacts(artifacts: Any, *, output_root: str | Path | None = None) -> dict[str, str]:
    root = Path(output_root) if output_root else project_path("outputs")
    models_dir = root / "models"
    latest_model_path = models_dir / "latest_model.joblib"
    backend_model_path = models_dir / f"topoculture_{artifacts.backend}.joblib"
    metadata_path = models_dir / "model_metadata.json"
    ensure_parent(latest_model_path)

    bundle = {
        "pipeline": artifacts.pipeline,
        "backend": artifacts.backend,
        "metrics": artifacts.metrics,
        "feature_columns": artifacts.feature_columns,
        "categorical_columns": artifacts.categorical_columns,
        "numeric_columns": artifacts.numeric_columns,
        "model_details": getattr(artifacts.pipeline, "export_metadata", lambda: {})(),
    }
    dump(bundle, latest_model_path)
    dump(bundle, backend_model_path)
    metadata_path.write_text(
        json.dumps(
            {
                "saved_at": datetime.now().isoformat(timespec="seconds"),
                "backend": artifacts.backend,
                "metrics": artifacts.metrics,
                "feature_columns": artifacts.feature_columns,
                "model_details": getattr(artifacts.pipeline, "export_metadata", lambda: {})(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "latest_model": str(latest_model_path),
        "backend_model": str(backend_model_path),
        "model_metadata": str(metadata_path),
    }
