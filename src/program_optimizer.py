from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import pandas as pd

from .data_collect import build_inference_frame
from .features import compute_blind_spot_score, region_options
from .train_xgboost import predict_demand


PROGRAM_TEMPLATES = [
    {
        "program_code": "night_pop_up",
        "program_label": "야간 문화 팝업",
        "target_audience_key": "youth",
        "cost_units": 8,
        "late_gap_weight": 1.25,
        "facility_gap_weight": 0.95,
        "tourism_weight": 0.55,
        "transit_bonus_weight": 0.30,
        "feasibility_base": 0.72,
    },
    {
        "program_code": "family_weekend",
        "program_label": "가족 주말 체험",
        "target_audience_key": "family",
        "cost_units": 10,
        "late_gap_weight": 0.55,
        "facility_gap_weight": 1.05,
        "tourism_weight": 0.35,
        "transit_bonus_weight": 0.45,
        "feasibility_base": 0.76,
    },
    {
        "program_code": "mobile_library",
        "program_label": "이동형 도서·문화 서비스",
        "target_audience_key": "senior",
        "cost_units": 7,
        "late_gap_weight": 0.70,
        "facility_gap_weight": 1.30,
        "tourism_weight": 0.15,
        "transit_bonus_weight": 0.20,
        "feasibility_base": 0.80,
    },
    {
        "program_code": "festival_boost",
        "program_label": "지역 연계 축제 확장",
        "target_audience_key": "common",
        "cost_units": 12,
        "late_gap_weight": 0.45,
        "facility_gap_weight": 0.65,
        "tourism_weight": 1.10,
        "transit_bonus_weight": 0.25,
        "feasibility_base": 0.68,
    },
]


STRATEGIES = {
    "equity_first": {
        "label": "형평 우선형",
        "description": "문화 공백과 취약계층 접근성 개선을 먼저 봅니다.",
        "blind_spot_weight": 0.42,
        "demand_weight": 0.20,
        "audience_weight": 0.18,
        "feasibility_weight": 0.20,
        "constraints": {
            "max_programs_per_region": 1,
            "min_regions_covered": 3,
            "min_audience_focus_matches": 1,
            "min_priority_region_count": 1,
        },
    },
    "demand_first": {
        "label": "수요 우선형",
        "description": "다음 달 수요가 높은 지역에 프로그램을 몰아줍니다.",
        "blind_spot_weight": 0.24,
        "demand_weight": 0.42,
        "audience_weight": 0.14,
        "feasibility_weight": 0.20,
        "constraints": {
            "max_programs_per_region": 2,
            "min_regions_covered": 2,
        },
    },
    "quick_win": {
        "label": "빠른 실행형",
        "description": "준비가 쉬운 프로그램을 빠르게 배치합니다.",
        "blind_spot_weight": 0.23,
        "demand_weight": 0.20,
        "audience_weight": 0.12,
        "feasibility_weight": 0.45,
        "constraints": {
            "max_programs_per_region": 2,
            "min_regions_covered": 2,
        },
    },
}


@dataclass
class AllocationSolution:
    scenario_key: str
    scenario_label: str
    description: str
    total_cost: int
    selected_count: int
    total_impact: float
    average_blind_spot: float
    regions_covered: int
    selected_actions: pd.DataFrame


def _audience_fit(program: dict, audience_focus_key: str) -> float:
    if program["target_audience_key"] == "common":
        return 0.78
    return 1.0 if program["target_audience_key"] == audience_focus_key else 0.62


def _segment_key(config: dict, segment_label: str) -> str:
    segments = config["recommendations"]["audience_segments"]
    mapping = {
        segments[0]: "youth",
        segments[1]: "family",
        segments[2]: "senior",
    }
    return mapping.get(segment_label, "youth")


def _segment_label(config: dict, segment_key: str) -> str:
    segments = config["recommendations"]["audience_segments"]
    mapping = {
        "youth": segments[0],
        "family": segments[1],
        "senior": segments[2],
        "common": "공통",
    }
    return mapping[segment_key]


def _facility_gap_score(inference_row: pd.Series) -> float:
    return max(0.0, 1.15 - float(inference_row["facility_supply_index"]))


def _feasibility_score(program: dict, inference_row: pd.Series) -> float:
    transit = float(inference_row["transit_access_index"])
    facilities = float(inference_row["facility_supply_index"])
    base = program["feasibility_base"] + transit * program["transit_bonus_weight"] + facilities * 0.08
    return round(min(1.0, base), 3)


def _expected_impact(program: dict, inference_row: pd.Series, blind_spot_score: float, predicted_demand: float) -> float:
    late_gap = float(inference_row["late_culture_gap"])
    tourism = float(inference_row["tourism_pull_index"])
    facility_gap = _facility_gap_score(inference_row)
    impact = blind_spot_score * 0.46
    impact += predicted_demand * 0.18
    impact += late_gap * 18 * program["late_gap_weight"]
    impact += facility_gap * 16 * program["facility_gap_weight"]
    impact += tourism * 12 * program["tourism_weight"]
    return round(max(0.0, impact), 2)


def build_program_candidates(
    config: dict,
    artifacts,
    month: str,
    weekend_intensity: float,
    tourism_boost: float,
    audience_focus: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    audience_focus_key = _segment_key(config, audience_focus)

    for region in region_options(config):
        inference = build_inference_frame(
            config,
            region=region,
            month=month,
            weekend_intensity=weekend_intensity,
            tourism_boost=tourism_boost,
            audience_focus=audience_focus,
        )
        inference_row = inference.iloc[0]
        predicted_demand = predict_demand(artifacts, inference)["predicted_demand_index"]
        blind_spot_score = compute_blind_spot_score(inference_row, predicted_demand)

        for program in PROGRAM_TEMPLATES:
            audience_fit = _audience_fit(program, audience_focus_key)
            feasibility = _feasibility_score(program, inference_row)
            expected_impact = _expected_impact(program, inference_row, blind_spot_score, predicted_demand)
            rows.append(
                {
                    "region": region,
                    "month": month,
                    "program_code": program["program_code"],
                    "program_label": program["program_label"],
                    "target_audience": _segment_label(config, program["target_audience_key"]),
                    "audience_focus": audience_focus,
                    "cost_units": int(program["cost_units"]),
                    "predicted_demand_index": round(predicted_demand, 2),
                    "blind_spot_score": round(blind_spot_score, 2),
                    "audience_fit": round(audience_fit, 2),
                    "feasibility_score": feasibility,
                    "expected_impact": expected_impact,
                    "audience_focus_match": int(program["target_audience_key"] == audience_focus_key),
                    "late_culture_gap": float(inference_row["late_culture_gap"]),
                    "facility_supply_index": float(inference_row["facility_supply_index"]),
                    "transit_access_index": float(inference_row["transit_access_index"]),
                    "vulnerable_population_index": float(inference_row["vulnerable_population_index"]),
                    "recommendation_reason": _recommendation_reason(
                        program_label=program["program_label"],
                        audience_focus=audience_focus,
                        blind_spot_score=blind_spot_score,
                        inference_row=inference_row,
                    ),
                }
            )

    return pd.DataFrame(rows)


def _normalize(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    minimum = float(series.min())
    maximum = float(series.max())
    if abs(maximum - minimum) < 1e-9:
        return pd.Series([0.5] * len(series), index=series.index)
    return (series - minimum) / (maximum - minimum)


def score_program_candidates(candidates: pd.DataFrame, strategy_key: str) -> pd.DataFrame:
    strategy = STRATEGIES[strategy_key]
    scored = candidates.copy()
    blind_norm = _normalize(scored["blind_spot_score"])
    demand_norm = _normalize(scored["predicted_demand_index"])
    audience_norm = _normalize(scored["audience_fit"])
    feasibility_norm = _normalize(scored["feasibility_score"])

    scored["utility_score"] = (
        blind_norm * strategy["blind_spot_weight"]
        + demand_norm * strategy["demand_weight"]
        + audience_norm * strategy["audience_weight"]
        + feasibility_norm * strategy["feasibility_weight"]
    )
    scored["utility_score"] = scored["utility_score"] * scored["expected_impact"]
    scored["utility_score"] = scored["utility_score"].round(3)
    threshold = float(scored["blind_spot_score"].quantile(0.75)) if not scored.empty else 0.0
    scored["priority_region_flag"] = (scored["blind_spot_score"] >= threshold).astype(int)
    return scored.sort_values("utility_score", ascending=False).reset_index(drop=True)


def _constraints_satisfied(selected: pd.DataFrame, constraints: dict[str, int], max_programs: int) -> bool:
    if selected.empty:
        return False

    max_programs_per_region = int(constraints.get("max_programs_per_region", max_programs))
    min_regions_covered = min(int(constraints.get("min_regions_covered", 1)), max_programs)
    min_audience_focus_matches = min(int(constraints.get("min_audience_focus_matches", 0)), len(selected))
    min_priority_region_count = min(int(constraints.get("min_priority_region_count", 0)), len(selected))

    if int(selected.groupby("region").size().max()) > max_programs_per_region:
        return False
    if int(selected["region"].nunique()) < min_regions_covered:
        return False
    if int(selected["audience_focus_match"].sum()) < min_audience_focus_matches:
        return False
    if int(selected["priority_region_flag"].sum()) < min_priority_region_count:
        return False
    return True


def _solve_budgeted_selection(
    candidates: pd.DataFrame,
    budget_limit: int,
    max_programs: int,
    *,
    constraints: dict[str, int] | None = None,
) -> pd.DataFrame:
    item_count = len(candidates)
    best_indices: tuple[int, ...] = tuple()
    best_key: tuple[float, float, int, float] | None = None

    def evaluate_combinations(active_constraints: dict[str, int] | None) -> tuple[int, ...]:
        nonlocal best_indices, best_key
        best_indices = tuple()
        best_key = None
        for size in range(1, max_programs + 1):
            for indices in combinations(range(item_count), size):
                selected = candidates.iloc[list(indices)]
                total_cost = int(selected["cost_units"].sum())
                if total_cost > budget_limit:
                    continue
                if active_constraints and not _constraints_satisfied(selected, active_constraints, max_programs):
                    continue
                score_key = (
                    round(float(selected["utility_score"].sum()), 6),
                    round(float(selected["blind_spot_score"].sum()), 6),
                    int(selected["region"].nunique()),
                    -float(total_cost),
                )
                if best_key is None or score_key > best_key:
                    best_key = score_key
                    best_indices = indices
        return best_indices

    chosen_indices = evaluate_combinations(constraints)
    if not chosen_indices and constraints:
        fallback_constraints = {
            key: value
            for key, value in constraints.items()
            if key not in {"min_audience_focus_matches", "min_priority_region_count"}
        }
        chosen_indices = evaluate_combinations(fallback_constraints)
    if not chosen_indices and constraints:
        chosen_indices = evaluate_combinations({})

    if not chosen_indices:
        return candidates.head(0).copy()
    return candidates.iloc[list(chosen_indices)].sort_values("utility_score", ascending=False).reset_index(drop=True)


def optimize_program_portfolios(
    candidates: pd.DataFrame,
    *,
    budget_limit: int,
    max_programs: int,
) -> dict[str, AllocationSolution]:
    solutions: dict[str, AllocationSolution] = {}
    for strategy_key, strategy in STRATEGIES.items():
        scored = score_program_candidates(candidates, strategy_key)
        selected = _solve_budgeted_selection(
            scored,
            budget_limit,
            max_programs,
            constraints=strategy.get("constraints"),
        )
        solutions[strategy_key] = AllocationSolution(
            scenario_key=strategy_key,
            scenario_label=strategy["label"],
            description=strategy["description"],
            total_cost=int(selected["cost_units"].sum()) if not selected.empty else 0,
            selected_count=len(selected),
            total_impact=round(float(selected["expected_impact"].sum()), 2) if not selected.empty else 0.0,
            average_blind_spot=round(float(selected["blind_spot_score"].mean()), 2) if not selected.empty else 0.0,
            regions_covered=int(selected["region"].nunique()) if not selected.empty else 0,
            selected_actions=selected,
        )
    return solutions


def build_program_frontier(
    candidates: pd.DataFrame,
    *,
    budget_limit: int,
    max_programs: int,
) -> pd.DataFrame:
    rows: list[dict] = []
    for strategy_key in STRATEGIES:
        scored = score_program_candidates(candidates, strategy_key)
        for size in range(1, max_programs + 1):
            selected = _solve_budgeted_selection(
                scored,
                budget_limit,
                size,
                constraints=STRATEGIES[strategy_key].get("constraints"),
            )
            if selected.empty:
                continue
            rows.append(
                {
                    "scenario_key": strategy_key,
                    "scenario_label": STRATEGIES[strategy_key]["label"],
                    "max_programs": size,
                    "total_cost": int(selected["cost_units"].sum()),
                    "total_impact": round(float(selected["expected_impact"].sum()), 2),
                    "regions_covered": int(selected["region"].nunique()),
                    "average_blind_spot": round(float(selected["blind_spot_score"].mean()), 2),
                }
            )
    return pd.DataFrame(rows)


def _recommendation_reason(
    *,
    program_label: str,
    audience_focus: str,
    blind_spot_score: float,
    inference_row: pd.Series,
) -> str:
    reasons: list[str] = []
    if blind_spot_score >= 40:
        reasons.append("문화 공백 점수가 높습니다")
    if float(inference_row["late_culture_gap"]) >= 0.45:
        reasons.append("야간 문화 공백이 큽니다")
    if float(inference_row["facility_supply_index"]) <= 0.75:
        reasons.append("시설 공급이 충분하지 않습니다")
    if float(inference_row["vulnerable_population_index"]) >= 0.60:
        reasons.append("취약계층 접근성 개선 필요가 큽니다")
    reasons.append(f"{audience_focus} 대상 프로그램 적합도가 있습니다")
    return f"{program_label}: " + ", ".join(reasons[:3])
