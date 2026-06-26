from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import load_config
from src.data_collect import load_or_create_dataset
from src.program_optimizer import build_program_candidates, build_program_frontier, optimize_program_portfolios
from src.train_xgboost import train_model


def test_program_optimizer_outputs():
    config = load_config()
    dataset = load_or_create_dataset(config)
    artifacts = train_model(config, dataset)

    candidates = build_program_candidates(
        config,
        artifacts,
        month="2026-02",
        weekend_intensity=0.88,
        tourism_boost=0.03,
        audience_focus=config["recommendations"]["audience_segments"][1],
    )

    assert not candidates.empty
    assert {"region", "program_label", "cost_units", "expected_impact", "recommendation_reason"}.issubset(
        set(candidates.columns)
    )

    solutions = optimize_program_portfolios(candidates, budget_limit=24, max_programs=3)
    assert {"equity_first", "demand_first", "quick_win"}.issubset(set(solutions.keys()))
    assert solutions["equity_first"].total_cost <= 24
    assert solutions["equity_first"].selected_count <= 3
    assert solutions["equity_first"].regions_covered >= 3
    assert solutions["equity_first"].selected_actions["region"].nunique() == len(
        solutions["equity_first"].selected_actions
    )
    assert int(solutions["equity_first"].selected_actions["audience_focus_match"].sum()) >= 1

    frontier = build_program_frontier(candidates, budget_limit=24, max_programs=3)
    assert not frontier.empty
    assert {"scenario_key", "total_cost", "total_impact"}.issubset(frontier.columns)
