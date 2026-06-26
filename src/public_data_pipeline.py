from __future__ import annotations

import json
import re
from calendar import monthrange
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .config import load_config
from .culture_api import CultureApiClient, CultureApiError
from .data_collect import build_dataset_from_snapshot, save_processed_dataset
from .live_snapshot import load_fallback_snapshot
from .persistence import persist_model_artifacts
from .train_xgboost import train_model
from .utils import ensure_parent, project_path


REGION_ALIASES = {
    "Seoul": {"seoul", "서울", "서울특별시"},
    "Busan": {"busan", "부산", "부산광역시"},
    "Gangwon": {"gangwon", "강원", "강원도", "강원특별자치도"},
    "Jeonbuk": {"jeonbuk", "전북", "전라북도", "전북특별자치도"},
    "Jeonnam": {"jeonnam", "전남", "전라남도"},
    "Jeju": {"jeju", "제주", "제주도", "제주특별자치도"},
}


def _normalize_text(value: str) -> str:
    return re.sub(r"[\s\-\._,()/]", "", value).lower()


def _path_from_config(config: dict, key: str) -> Path | None:
    relative_path = config["data"].get(key)
    if not relative_path:
        return None
    return project_path(relative_path)


def _collection_months(config: dict) -> list[str]:
    count = int(config["live_data"].get("collection_months", 6))
    current = pd.Period(datetime.now().strftime("%Y-%m"), freq="M")
    return [str(current - offset) for offset in range(count - 1, -1, -1)]


def _month_bounds(month_text: str) -> tuple[str, str]:
    period = pd.Period(month_text, freq="M")
    last_day = monthrange(period.year, period.month)[1]
    return f"{period.year:04d}{period.month:02d}01", f"{period.year:04d}{period.month:02d}{last_day:02d}"


def _candidate_region_texts(item: dict[str, Any]) -> list[str]:
    preferred_keys = [
        "sido",
        "sigungu",
        "guname",
        "area",
        "place",
        "placeAddr",
        "addr",
        "rdnmadr",
        "lnmadr",
        "fcltyNm",
        "title",
        "subject",
    ]
    values: list[str] = []
    for key in preferred_keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            values.append(value.strip())
    return values


def _match_region(item: dict[str, Any], config: dict) -> str | None:
    texts = _candidate_region_texts(item)
    canonical_aliases = {
        region: {_normalize_text(region), _normalize_text(config["regions"][region]["display_name_ko"]), *[_normalize_text(alias) for alias in aliases]}
        for region, aliases in REGION_ALIASES.items()
    }

    for text in texts:
        normalized = _normalize_text(text)
        for region, aliases in canonical_aliases.items():
            if any(alias and alias in normalized for alias in aliases):
                return region
    return None


def _parse_month_text(value: str) -> str | None:
    patterns = [
        r"(?P<year>20\d{2})[-./]?(?P<month>\d{2})[-./]?(?P<day>\d{2})",
        r"(?P<year>20\d{2})[-./]?(?P<month>\d{2})",
    ]
    for pattern in patterns:
        match = re.search(pattern, value)
        if match:
            year = int(match.group("year"))
            month = int(match.group("month"))
            return str(pd.Period(year=year, month=month, freq="M"))
    return None


def _event_month(item: dict[str, Any], fallback_month: str) -> str:
    for key in ("startDate", "startdate", "from", "period", "eventPeriod", "openDt"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            month_text = _parse_month_text(value)
            if month_text:
                return month_text
    return fallback_month


def collect_public_data_bundle(
    config: dict,
    *,
    client: CultureApiClient | None = None,
    months: list[str] | None = None,
) -> dict[str, Any]:
    api_client = client or CultureApiClient(timeout=config["live_data"]["timeout_seconds"])
    if not api_client.enabled:
        raise CultureApiError("CULTURE_API_KEY is required to collect official public data.")

    months = months or _collection_months(config)
    service_types = config["live_data"].get("service_types", ["A", "B", "C"])
    event_rows = int(config["live_data"].get("event_rows_per_page", 80))
    facility_rows = int(config["live_data"].get("facility_rows_per_page", 200))
    max_pages = int(config["live_data"].get("max_pages", 4))

    events: list[dict[str, Any]] = []
    for month_text in months:
        from_date, to_date = _month_bounds(month_text)
        for service_type in service_types:
            for item in api_client.iter_period_events(
                from_date=from_date,
                to_date=to_date,
                rows=event_rows,
                max_pages=max_pages,
                service_type=service_type,
            ):
                events.append({**item, "_collection_month": month_text, "_service_type": service_type})

    facilities: dict[str, list[dict[str, Any]]] = {}
    for operation in config["live_data"].get("facility_operations", []):
        facilities[operation] = [
            {**item, "_operation": operation}
            for item in api_client.iter_region_facilities(operation=operation, rows=facility_rows, max_pages=max_pages)
        ]

    return {
        "source": "official_public_data",
        "collected_at": datetime.now().isoformat(timespec="seconds"),
        "months": months,
        "events": events,
        "facilities": facilities,
        "meta": {
            "service_types": list(service_types),
            "event_count": len(events),
            "facility_counts": {operation: len(items) for operation, items in facilities.items()},
        },
    }


def save_raw_bundle(bundle: dict[str, Any], config: dict) -> str:
    path = _path_from_config(config, "raw_bundle_path")
    if path is None:
        raise FileNotFoundError("raw_bundle_path is not configured.")
    ensure_parent(path)
    path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def build_event_signal_frame(config: dict, bundle: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    months = bundle.get("months", [])
    for item in bundle.get("events", []):
        region = _match_region(item, config)
        if not region:
            continue
        month_text = _event_month(item, item.get("_collection_month", months[0] if months else "2026-01"))
        rows.append(
            {
                "region": region,
                "month": month_text,
                "service_type": item.get("_service_type", ""),
                "title": item.get("title") or item.get("subject") or "",
            }
        )

    if rows:
        frame = pd.DataFrame(rows)
        grouped = (
            frame.groupby(["region", "month"], as_index=False)
            .agg(
                event_count=("title", "count"),
                unique_title_count=("title", "nunique"),
                festival_count=("service_type", lambda series: int((series == "B").sum())),
                education_count=("service_type", lambda series: int((series == "C").sum())),
            )
        )
    else:
        grouped = pd.DataFrame(columns=["region", "month", "event_count", "unique_title_count", "festival_count", "education_count"])

    month_index = months or _collection_months(config)
    all_rows = pd.MultiIndex.from_product(
        [list(config["regions"].keys()), month_index],
        names=["region", "month"],
    ).to_frame(index=False)
    merged = all_rows.merge(grouped, on=["region", "month"], how="left").fillna(0)
    merged["event_count"] = merged["event_count"].astype(int)
    merged["unique_title_count"] = merged["unique_title_count"].astype(int)
    merged["festival_count"] = merged["festival_count"].astype(int)
    merged["education_count"] = merged["education_count"].astype(int)
    max_event_count = max(int(merged["event_count"].max()), 1)
    merged["event_pressure"] = merged["event_count"] / max_event_count
    return merged.sort_values(["region", "month"]).reset_index(drop=True)


def save_event_signal_frame(frame: pd.DataFrame, config: dict) -> str:
    path = _path_from_config(config, "processed_event_signals_path")
    if path is None:
        raise FileNotFoundError("processed_event_signals_path is not configured.")
    ensure_parent(path)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def _collect_unmatched_examples(items: list[dict[str, Any]], config: dict, limit: int = 5) -> list[str]:
    examples: list[str] = []
    seen: set[str] = set()
    for item in items:
        if _match_region(item, config):
            continue
        for text in _candidate_region_texts(item):
            normalized = _normalize_text(text)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            examples.append(text)
            break
        if len(examples) >= limit:
            break
    return examples


def build_data_quality_report(config: dict, bundle: dict[str, Any]) -> dict[str, Any]:
    event_items = bundle.get("events", [])
    matched_event_records = sum(1 for item in event_items if _match_region(item, config))
    total_event_records = len(event_items)
    unmatched_event_records = total_event_records - matched_event_records

    facility_items = [item for items in bundle.get("facilities", {}).values() for item in items]
    matched_facility_records = sum(1 for item in facility_items if _match_region(item, config))
    total_facility_records = len(facility_items)
    unmatched_facility_records = total_facility_records - matched_facility_records

    per_operation: dict[str, dict[str, float | int]] = {}
    for operation, items in bundle.get("facilities", {}).items():
        matched_count = sum(1 for item in items if _match_region(item, config))
        total_count = len(items)
        per_operation[operation] = {
            "total_records": int(total_count),
            "matched_records": int(matched_count),
            "unmatched_records": int(total_count - matched_count),
            "match_rate": round(float(matched_count / total_count), 4) if total_count else 1.0,
        }

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "bundle_source": bundle.get("source"),
        "collected_at": bundle.get("collected_at"),
        "months": bundle.get("months", []),
        "total_event_records": int(total_event_records),
        "matched_event_records": int(matched_event_records),
        "unmatched_event_records": int(unmatched_event_records),
        "event_match_rate": round(float(matched_event_records / total_event_records), 4) if total_event_records else 1.0,
        "total_facility_records": int(total_facility_records),
        "matched_facility_records": int(matched_facility_records),
        "unmatched_facility_records": int(unmatched_facility_records),
        "facility_match_rate": round(float(matched_facility_records / total_facility_records), 4) if total_facility_records else 1.0,
        "facility_match_rate_by_operation": per_operation,
        "top_unmatched_examples": {
            "events": _collect_unmatched_examples(event_items, config),
            "facilities": _collect_unmatched_examples(facility_items, config),
        },
    }


def save_data_quality_report(report: dict[str, Any], *, output_root: str | Path | None = None) -> str:
    root = Path(output_root) if output_root else project_path("outputs")
    path = root / "reports" / "data_quality_report.json"
    ensure_parent(path)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def _facility_region_counts(config: dict, items: list[dict[str, Any]]) -> dict[str, int]:
    counts: defaultdict[str, int] = defaultdict(int)
    for item in items:
        region = _match_region(item, config)
        if region:
            counts[region] += 1
    return dict(counts)


def _dynamic_recommendations(base: list[str], *, event_total: int, facility_total: int, late_gap: float) -> list[str]:
    recommendations = list(base)
    if event_total < 8:
        recommendations.append("공식 행사 건수가 적은 지역으로 보여 생활권 단위 상설·순회 프로그램 보강이 필요합니다.")
    if facility_total < 4:
        recommendations.append("공공 문화시설 밀도가 낮아 이동형 콘텐츠나 거점-순회형 운영 전략이 유효합니다.")
    if late_gap >= 0.5:
        recommendations.append("야간 문화 접근 공백이 커서 저녁 시간대 프로그램과 귀가 동선 연계가 중요합니다.")
    return recommendations[:4]


def build_processed_snapshot(
    config: dict,
    bundle: dict[str, Any],
    event_signals: pd.DataFrame | None = None,
) -> dict[str, Any]:
    fallback = load_fallback_snapshot(config)
    event_signals = event_signals if event_signals is not None else build_event_signal_frame(config, bundle)
    months = bundle.get("months", [])
    month_count = max(len(months), 1)

    facility_counts = {
        operation: _facility_region_counts(config, items)
        for operation, items in bundle.get("facilities", {}).items()
    }
    house_counts = facility_counts.get("clifClhsv1", {})
    library_counts = facility_counts.get("clifNtnLbrryv1", {})

    average_events = event_signals.groupby("region")["event_count"].mean().to_dict()
    max_average_events = max([float(value) for value in average_events.values()] + [1.0])
    max_facility_score = max(
        [float(house_counts.get(region, 0) + 0.7 * library_counts.get(region, 0)) for region in config["regions"].keys()]
        + [1.0]
    )

    regions: dict[str, dict[str, Any]] = {}
    for region in config["regions"].keys():
        base = fallback["regions"][region]
        region_rows = event_signals[event_signals["region"] == region]
        total_events = int(region_rows["event_count"].sum())
        average_event = float(average_events.get(region, 0.0))
        event_pressure = average_event / max_average_events
        facility_total = int(house_counts.get(region, 0))
        national_library_total = int(library_counts.get(region, 0))
        facility_score = facility_total + 0.7 * national_library_total
        facility_pressure = facility_score / max_facility_score

        regions[region] = {
            **base,
            "cultural_event_supply": round(base["cultural_event_supply"] * 0.55 + event_pressure * 0.45, 2),
            "facility_supply_index": round(base["facility_supply_index"] * 0.55 + facility_pressure * 0.45, 2),
            "official_event_count": total_events,
            "official_facility_count": facility_total,
            "official_library_count": national_library_total,
            "source_notes": (
                f"최근 {month_count}개월 공식 문화행사 {total_events}건, 문화의집 {facility_total}건, "
                f"국립도서관 {national_library_total}건을 반영한 공공데이터 스냅샷입니다."
            ),
            "recommendations": _dynamic_recommendations(
                base["recommendations"],
                event_total=total_events,
                facility_total=facility_total + national_library_total,
                late_gap=float(base["late_culture_gap"]),
            ),
        }

    return {
        "source": "processed_public_data",
        "api_enabled": False,
        "collected_at": bundle.get("collected_at"),
        "months": months,
        "meta": {
            **bundle.get("meta", {}),
            "events_count": int(event_signals["event_count"].sum()),
            "facilities_count": sum(house_counts.values()),
            "libraries_count": sum(library_counts.values()),
        },
        "regions": regions,
    }


def save_processed_snapshot(snapshot: dict[str, Any], config: dict) -> str:
    path = _path_from_config(config, "processed_snapshot_path")
    if path is None:
        raise FileNotFoundError("processed_snapshot_path is not configured.")
    ensure_parent(path)
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def refresh_public_data_pipeline(
    config: dict | None = None,
    *,
    client: CultureApiClient | None = None,
) -> dict[str, Any]:
    config = config or load_config()
    bundle = collect_public_data_bundle(config, client=client)
    raw_path = save_raw_bundle(bundle, config)
    event_signals = build_event_signal_frame(config, bundle)
    event_signal_path = save_event_signal_frame(event_signals, config)
    data_quality_report = build_data_quality_report(config, bundle)
    data_quality_report_path = save_data_quality_report(data_quality_report)
    snapshot = build_processed_snapshot(config, bundle, event_signals)
    snapshot_path = save_processed_snapshot(snapshot, config)
    dataset = build_dataset_from_snapshot(config, snapshot, monthly_signals=event_signals[["region", "month", "event_count"]])
    dataset_path = save_processed_dataset(dataset, config)
    artifacts = train_model(config, dataset)
    model_paths = persist_model_artifacts(artifacts)

    return {
        "raw_bundle": raw_path,
        "event_signals": event_signal_path,
        "data_quality_report": data_quality_report_path,
        "processed_snapshot": snapshot_path,
        "processed_dataset": dataset_path,
        "model_paths": model_paths,
        "metrics": artifacts.metrics,
        "backend": artifacts.backend,
    }


if __name__ == "__main__":
    try:
        summary = refresh_public_data_pipeline()
    except CultureApiError as exc:
        raise SystemExit(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
