from __future__ import annotations

import pandas as pd

from .data_collect import load_or_create_dataset
from .live_snapshot import get_region_snapshot


def region_options(config: dict) -> list[str]:
    return list(config["regions"].keys())


def month_options(config: dict) -> list[str]:
    dataset = load_or_create_dataset(config)
    last_month = pd.Period(dataset["month"].max(), freq="M")
    return [str(last_month + 1), str(last_month + 2), str(last_month + 3)]


def compute_blind_spot_score(inference_row: pd.Series, predicted_demand: float) -> float:
    return round(
        predicted_demand * 0.45
        - inference_row["facility_supply_index"] * 16
        + inference_row["vulnerable_population_index"] * 18
        + inference_row["late_culture_gap"] * 14
        - inference_row["transit_access_index"] * 8,
        2,
    )


def ranked_blind_spots(
    config: dict,
    artifacts,
    month: str,
    weekend_intensity: float,
    tourism_boost: float,
    audience_focus: str,
) -> pd.DataFrame:
    from .data_collect import build_inference_frame
    from .train_xgboost import predict_demand

    rows = []
    for region in region_options(config):
        inference = build_inference_frame(
            config,
            region=region,
            month=month,
            weekend_intensity=weekend_intensity,
            tourism_boost=tourism_boost,
            audience_focus=audience_focus,
        )
        predicted = predict_demand(artifacts, inference)["predicted_demand_index"]
        score = compute_blind_spot_score(inference.iloc[0], predicted)
        rows.append(
            {
                "region": region,
                "predicted_demand_index": round(predicted, 2),
                "blind_spot_score": score,
                "facility_supply_index": inference.iloc[0]["facility_supply_index"],
            }
        )
    return pd.DataFrame(rows).sort_values("blind_spot_score", ascending=False).reset_index(drop=True)


def recommendation_messages(config: dict, region: str, audience_focus: str) -> list[str]:
    snapshot = get_region_snapshot(config)
    base = snapshot["regions"][region]["recommendations"]
    focus_map = {
        "청년": "청년층 대상 야간·퇴근 후 프로그램 비중을 늘리는 편이 좋습니다.",
        "가족": "가족 단위 주말 체험형 프로그램과 실내 연계 콘텐츠를 우선 권장합니다.",
        "시니어": "낮 시간대 이동 부담이 적은 생활밀착형 프로그램을 우선 권장합니다.",
    }
    return base + [focus_map[audience_focus]]
