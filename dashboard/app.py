from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import load_config
from src.data_collect import build_inference_frame, load_or_create_dataset
from src.explain_shap import global_feature_importance, local_feature_explanation
from src.features import compute_blind_spot_score, month_options, recommendation_messages, region_options
from src.live_snapshot import get_region_snapshot
from src.persistence import persist_model_artifacts, persist_snapshot_outputs
from src.program_optimizer import STRATEGIES, build_program_candidates, build_program_frontier, optimize_program_portfolios
from src.train_xgboost import predict_demand, train_model


st.set_page_config(page_title="TopoCulture", page_icon="🎚️", layout="wide")


@st.cache_data
def get_config() -> dict:
    return load_config()


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_or_create_dataset(get_config())


@st.cache_resource
def get_artifacts():
    return train_model(get_config(), get_dataset())


@st.cache_data(ttl=3600)
def get_snapshot() -> dict:
    return get_region_snapshot(get_config())


config = get_config()
dataset = get_dataset()
artifacts = get_artifacts()
snapshot = get_snapshot()
model_paths = persist_model_artifacts(artifacts)

st.title("🎚️ TopoCulture")
st.caption("지역 문화 수요를 예측하고, 예산 안에서 어떤 프로그램을 어디에 먼저 배치할지 제안하는 문화 의사결정 MVP입니다.")

region = st.sidebar.selectbox("지역", region_options(config))
month = st.sidebar.selectbox("예측 월", month_options(config))
weekend_intensity = st.sidebar.slider("주말 활력도", 0.65, 1.10, 0.84, 0.01)
tourism_boost = st.sidebar.slider("관광 수요 가중", -0.10, 0.20, 0.04, 0.01)
audience_focus = st.sidebar.selectbox("우선 대상", config["recommendations"]["audience_segments"])
portfolio_budget = st.sidebar.slider("프로그램 예산 단위", 12, 40, 24, 1)
max_programs = st.sidebar.slider("최대 프로그램 수", 1, 6, 3, 1)
strategy_key = st.sidebar.selectbox(
    "배치 전략",
    list(STRATEGIES.keys()),
    format_func=lambda key: STRATEGIES[key]["label"],
)

inference_frame = build_inference_frame(
    config,
    region=region,
    month=month,
    weekend_intensity=weekend_intensity,
    tourism_boost=tourism_boost,
    audience_focus=audience_focus,
)
prediction = predict_demand(artifacts, inference_frame)
predicted_demand = prediction["predicted_demand_index"]
blind_spot_score = compute_blind_spot_score(inference_frame.iloc[0], predicted_demand)
local_explanation = local_feature_explanation(artifacts, inference_frame)
global_importance = global_feature_importance(artifacts)
recommendations = recommendation_messages(config, region, audience_focus)

candidates = build_program_candidates(
    config,
    artifacts,
    month=month,
    weekend_intensity=weekend_intensity,
    tourism_boost=tourism_boost,
    audience_focus=audience_focus,
)
portfolios = optimize_program_portfolios(
    candidates,
    budget_limit=portfolio_budget,
    max_programs=max_programs,
)
selected_solution = portfolios[strategy_key]
frontier = build_program_frontier(
    candidates,
    budget_limit=portfolio_budget,
    max_programs=max_programs,
)

ranking = (
    candidates.groupby("region", as_index=False)
    .agg(
        predicted_demand_index=("predicted_demand_index", "max"),
        blind_spot_score=("blind_spot_score", "max"),
        best_program=("program_label", "first"),
    )
    .sort_values("blind_spot_score", ascending=False)
    .reset_index(drop=True)
)

snapshot_payload = {
    "region": region,
    "month": month,
    "audience_focus": audience_focus,
    "predicted_demand_index": round(predicted_demand, 2),
    "blind_spot_score": blind_spot_score,
    "portfolio_strategy": STRATEGIES[strategy_key]["label"],
    "portfolio_budget": portfolio_budget,
    "selected_program_count": selected_solution.selected_count,
    "portfolio_total_impact": selected_solution.total_impact,
    "top_rankings": ranking.head(6).to_dict(orient="records"),
}
saved_paths = persist_snapshot_outputs(
    snapshot_payload,
    ranking,
    portfolio=selected_solution.selected_actions,
    frontier=frontier,
)

top_left, top_mid, top_right, top_extra = st.columns([1.0, 1.0, 1.0, 1.2])
with top_left:
    st.metric("예측 수요지수", f"{predicted_demand:.1f}")
    st.metric("문화 공백 점수", f"{blind_spot_score:.1f}")
with top_mid:
    st.metric("선택 전략", STRATEGIES[strategy_key]["label"])
    st.metric("예산 사용", f"{selected_solution.total_cost}/{portfolio_budget}")
with top_right:
    st.metric("선정 프로그램 수", selected_solution.selected_count)
    st.metric("예상 총효과", f"{selected_solution.total_impact:.1f}")
with top_extra:
    st.metric("모델 백엔드", artifacts.backend)
    st.metric("R²", f"{artifacts.metrics['r2']:.3f}")

chart_col, frontier_col = st.columns([1.15, 1.0])
with chart_col:
    ranking_chart = px.bar(
        ranking.head(6),
        x="region",
        y="blind_spot_score",
        color="predicted_demand_index",
        title="우선 배치 검토 지역",
        hover_data=["best_program"],
    )
    st.plotly_chart(ranking_chart, use_container_width=True)

with frontier_col:
    if not frontier.empty:
        frontier_chart = px.scatter(
            frontier,
            x="total_cost",
            y="total_impact",
            color="scenario_label",
            size="regions_covered",
            hover_data=["max_programs", "average_blind_spot"],
            title="전략별 배치 프런티어",
        )
        st.plotly_chart(frontier_chart, use_container_width=True)

brief_col, plan_col = st.columns([1.0, 1.2])
with brief_col:
    st.subheader("지역 브리핑")
    st.write(f"- 지역: `{region}`")
    st.write(f"- 예측 월: `{month}`")
    st.write(f"- 우선 대상: `{audience_focus}`")
    st.write(f"- 공급지수: `{inference_frame.iloc[0]['facility_supply_index']:.2f}`")
    st.write(f"- 취약계층지수: `{inference_frame.iloc[0]['vulnerable_population_index']:.2f}`")
    st.write(f"- 이동접근지수: `{inference_frame.iloc[0]['transit_access_index']:.2f}`")

    st.subheader("추천 액션")
    for item in recommendations:
        st.markdown(f"- {item}")

with plan_col:
    st.subheader("프로그램 배치안")
    st.caption(STRATEGIES[strategy_key]["description"])
    if selected_solution.selected_actions.empty:
        st.info("현재 예산과 조건으로 선택된 프로그램이 없습니다.")
    else:
        st.dataframe(
            selected_solution.selected_actions[
                ["region", "program_label", "cost_units", "expected_impact", "blind_spot_score", "recommendation_reason"]
            ].rename(
                columns={
                    "region": "지역",
                    "program_label": "프로그램",
                    "cost_units": "비용",
                    "expected_impact": "예상효과",
                    "blind_spot_score": "공백점수",
                    "recommendation_reason": "선정 이유",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

explain_col, official_col = st.columns([1.0, 1.0])
with explain_col:
    st.subheader("모델이 본 주요 요인")
    if not local_explanation.empty:
        display = local_explanation.rename(columns={"label": "요인", "contribution": "영향도", "method": "설명방식"})
        st.dataframe(
            display[[column for column in ["요인", "영향도", "설명방식"] if column in display.columns]].head(6),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("전역 중요도")
    if not global_importance.empty:
        feature_column = "feature" if "feature" in global_importance.columns else "label"
        importance_chart = px.bar(
            global_importance,
            x="importance",
            y=feature_column,
            orientation="h",
            title="학습된 주요 요인",
        )
        importance_chart.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(importance_chart, use_container_width=True)

with official_col:
    st.subheader("공식 데이터 스냅샷")
    region_snapshot = snapshot["regions"][region]
    st.write(f"- 데이터 모드: `{'api+fallback' if snapshot.get('api_enabled') else 'sample_fallback'}`")
    st.write(f"- 공급 힌트: {region_snapshot['source_notes']}")
    st.write(f"- 공식 이벤트 수: `{region_snapshot['official_event_count']}`")
    st.write(f"- 공식 시설 수: `{region_snapshot['official_facility_count']}`")
    st.write(f"- 공식 도서관 수: `{region_snapshot['official_library_count']}`")
    for link in config["regions"][region]["official_links"]:
        st.markdown(f"- [{link['label']}]({link['url']})")

st.subheader("후보 프로그램 전체 보기")
st.dataframe(
    candidates[
        [
            "region",
            "program_label",
            "target_audience",
            "cost_units",
            "predicted_demand_index",
            "blind_spot_score",
            "feasibility_score",
            "expected_impact",
        ]
    ].rename(
        columns={
            "region": "지역",
            "program_label": "프로그램",
            "target_audience": "대상층",
            "cost_units": "비용",
            "predicted_demand_index": "예측수요",
            "blind_spot_score": "공백점수",
            "feasibility_score": "실행성",
            "expected_impact": "예상효과",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.subheader("결과 저장")
st.caption(f"자동 저장 `{saved_paths['latest_snapshot']}`")
st.caption(f"랭킹 저장 `{saved_paths['ranking']}`")
st.caption(f"배치안 저장 `{saved_paths.get('portfolio', '-')}`")
st.caption(f"프런티어 저장 `{saved_paths.get('frontier', '-')}`")
st.caption(f"모델 저장 `{model_paths['backend_model']}`")
st.download_button(
    "배치 결과 JSON 다운로드",
    data=json.dumps(snapshot_payload, ensure_ascii=False, indent=2),
    file_name=f"topoculture_plan_{region.lower()}_{month}.json",
    mime="application/json",
)

st.subheader("학습 데이터 미리보기")
st.dataframe(dataset.head(12), use_container_width=True, hide_index=True)
