from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .live_snapshot import get_region_snapshot
from .utils import ensure_parent, project_path


PANEL_COLUMNS = [
    "region",
    "month",
    "month_num",
    "quarter",
    "is_peak_season",
    "weekend_intensity",
    "tourism_pull_index",
    "cultural_event_supply",
    "facility_supply_index",
    "museum_count",
    "library_count",
    "vulnerable_population_index",
    "transit_access_index",
    "late_culture_gap",
    "official_event_count",
    "official_facility_count",
    "official_library_count",
    "official_api_enabled",
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_3",
    "rolling_std_3",
    "current_demand_index",
]

AUDIENCE_BUMP = {
    "청년": 0.04,
    "가족": 0.02,
    "시니어": -0.01,
}


def _month_seasonality(month_num: int) -> float:
    return {
        1: 0.94,
        2: 0.92,
        3: 0.98,
        4: 1.04,
        5: 1.10,
        6: 1.08,
        7: 1.14,
        8: 1.16,
        9: 1.02,
        10: 1.06,
        11: 1.01,
        12: 1.09,
    }[month_num]


def _dataset_required_columns(config: dict) -> set[str]:
    return set(PANEL_COLUMNS) | {config["model"]["target_column"]}


def _dataset_path(config: dict, key: str) -> Path | None:
    relative_path = config["data"].get(key)
    if not relative_path:
        return None
    return project_path(relative_path)


def _build_region_context_from_snapshot(config: dict, snapshot: dict) -> dict[str, dict]:
    region_map = snapshot["regions"]
    contexts: dict[str, dict] = {}
    meta = snapshot.get("meta", {})

    for region, region_cfg in config["regions"].items():
        base = region_map[region]
        contexts[region] = {
            "display_name_ko": region_cfg["display_name_ko"],
            "tourism_bias": region_cfg["tourism_bias"],
            "density_bias": region_cfg["density_bias"],
            "cultural_event_supply": float(base["cultural_event_supply"]),
            "facility_supply_index": float(base["facility_supply_index"]),
            "museum_count": float(base["museum_count"]),
            "library_count": float(base["library_count"]),
            "vulnerable_population_index": float(base["vulnerable_population_index"]),
            "transit_access_index": float(base["transit_access_index"]),
            "late_culture_gap": float(base["late_culture_gap"]),
            "recommendations": list(base["recommendations"]),
            "official_links": region_cfg["official_links"],
            "source_notes": base["source_notes"],
            "official_event_count": int(meta.get("events_count", base["official_event_count"])),
            "official_facility_count": int(meta.get("facilities_count", base["official_facility_count"])),
            "official_library_count": int(meta.get("libraries_count", base["official_library_count"])),
            "official_api_enabled": int(bool(snapshot.get("api_enabled"))),
        }
    return contexts


def _build_region_context(config: dict) -> dict[str, dict]:
    return _build_region_context_from_snapshot(config, get_region_snapshot(config))


def _prepare_monthly_signal_map(monthly_signals: pd.DataFrame | None) -> dict[tuple[str, str], dict[str, float]]:
    if monthly_signals is None or monthly_signals.empty:
        return {}

    frame = monthly_signals.copy()
    if "event_count" not in frame.columns or "region" not in frame.columns or "month" not in frame.columns:
        return {}

    frame["month"] = frame["month"].astype(str)
    max_event_count = float(frame["event_count"].max()) if len(frame) else 0.0
    max_event_count = max(max_event_count, 1.0)
    frame["event_pressure"] = frame["event_count"].astype(float) / max_event_count

    signal_map: dict[tuple[str, str], dict[str, float]] = {}
    for row in frame.to_dict(orient="records"):
        signal_map[(row["region"], row["month"])] = {
            "event_count": float(row["event_count"]),
            "event_pressure": float(row["event_pressure"]),
        }
    return signal_map


def _build_dataset_from_contexts(
    config: dict,
    contexts: dict[str, dict],
    *,
    monthly_signals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(config["project"]["seed"])
    periods = int(config["project"]["periods"])
    start_month = pd.Period(config["project"]["start_month"], freq="M")
    signal_map = _prepare_monthly_signal_map(monthly_signals)
    rows: list[dict] = []

    for region, context in contexts.items():
        base = 62 * context["density_bias"] + 18 * context["tourism_bias"]
        base += 10 * context["cultural_event_supply"] + 8 * context["facility_supply_index"]
        base -= 6 * context["late_culture_gap"]
        base += 4 * context["transit_access_index"]

        for offset in range(periods):
            period = start_month + offset
            month_key = (region, str(period))
            signal = signal_map.get(month_key, {})
            event_count = int(round(signal.get("event_count", context["official_event_count"])))
            event_pressure = float(signal.get("event_pressure", context["cultural_event_supply"]))

            month_num = period.month
            quarter = period.quarter
            seasonality = _month_seasonality(month_num)
            peak = int(month_num in {5, 7, 8, 12})
            weekend_intensity = round(0.78 + 0.06 * math.sin(offset / 2.3) + rng.normal(0, 0.02), 2)
            tourism_pull = round(
                context["tourism_bias"] * seasonality
                + (0.06 if peak else -0.02)
                + 0.05 * event_pressure
                + rng.normal(0, 0.03),
                2,
            )
            effective_event_supply = round(context["cultural_event_supply"] * 0.65 + event_pressure * 0.35, 2)
            demand = base * seasonality
            demand += 16 * weekend_intensity
            demand += 12 * tourism_pull
            demand += 9 * effective_event_supply
            demand += 4.5 * context["vulnerable_population_index"]
            demand -= 7.5 * context["facility_supply_index"]
            demand += rng.normal(0, 4.0)
            demand = round(max(28.0, demand), 2)

            rows.append(
                {
                    "region": region,
                    "month": str(period),
                    "month_num": month_num,
                    "quarter": quarter,
                    "is_peak_season": peak,
                    "weekend_intensity": weekend_intensity,
                    "tourism_pull_index": tourism_pull,
                    "cultural_event_supply": effective_event_supply,
                    "facility_supply_index": context["facility_supply_index"],
                    "museum_count": context["museum_count"],
                    "library_count": context["library_count"],
                    "vulnerable_population_index": context["vulnerable_population_index"],
                    "transit_access_index": context["transit_access_index"],
                    "late_culture_gap": context["late_culture_gap"],
                    "official_event_count": event_count,
                    "official_facility_count": context["official_facility_count"],
                    "official_library_count": context["official_library_count"],
                    "official_api_enabled": context["official_api_enabled"],
                    "current_demand_index": demand,
                }
            )

    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["region", "month"]).reset_index(drop=True)

    grouped = frame.groupby("region")["current_demand_index"]
    frame["lag_1"] = grouped.shift(1)
    frame["lag_2"] = grouped.shift(2)
    frame["lag_3"] = grouped.shift(3)
    frame["rolling_mean_3"] = grouped.transform(lambda series: series.shift(1).rolling(3).mean())
    frame["rolling_std_3"] = grouped.transform(lambda series: series.shift(1).rolling(3).std())
    frame["next_month_demand_index"] = grouped.shift(-1)

    frame["rolling_std_3"] = frame["rolling_std_3"].fillna(0.0)
    frame = frame.dropna(
        subset=["lag_1", "lag_2", "lag_3", "rolling_mean_3", "next_month_demand_index"]
    ).reset_index(drop=True)
    return frame


def build_sample_dataset(config: dict, monthly_signals: pd.DataFrame | None = None) -> pd.DataFrame:
    contexts = _build_region_context(config)
    return _build_dataset_from_contexts(config, contexts, monthly_signals=monthly_signals)


def build_dataset_from_snapshot(
    config: dict,
    snapshot: dict,
    *,
    monthly_signals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    contexts = _build_region_context_from_snapshot(config, snapshot)
    return _build_dataset_from_contexts(config, contexts, monthly_signals=monthly_signals)


def save_dataset(frame: pd.DataFrame, path: Path) -> str:
    ensure_parent(path)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def save_sample_dataset(frame: pd.DataFrame, config: dict) -> str:
    dataset_path = _dataset_path(config, "sample_dataset_path")
    if dataset_path is None:
        raise FileNotFoundError("sample_dataset_path is not configured.")
    return save_dataset(frame, dataset_path)


def save_processed_dataset(frame: pd.DataFrame, config: dict) -> str:
    dataset_path = _dataset_path(config, "processed_dataset_path")
    if dataset_path is None:
        raise FileNotFoundError("processed_dataset_path is not configured.")
    return save_dataset(frame, dataset_path)


def _load_valid_dataset(path: Path, config: dict) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if _dataset_required_columns(config).issubset(frame.columns):
        return frame
    return None


def load_or_create_dataset(config: dict) -> pd.DataFrame:
    if config["live_data"].get("prefer_processed_dataset_if_available", False):
        processed_path = _dataset_path(config, "processed_dataset_path")
        if processed_path:
            processed = _load_valid_dataset(processed_path, config)
            if processed is not None:
                return processed

    sample_path = _dataset_path(config, "sample_dataset_path")
    if sample_path:
        sample = _load_valid_dataset(sample_path, config)
        if sample is not None:
            return sample

    frame = build_sample_dataset(config)
    save_sample_dataset(frame, config)
    return frame


def build_inference_frame(
    config: dict,
    *,
    region: str,
    month: str,
    weekend_intensity: float,
    tourism_boost: float,
    audience_focus: str,
) -> pd.DataFrame:
    dataset = load_or_create_dataset(config)
    region_rows = dataset[dataset["region"] == region].sort_values("month")
    latest = region_rows.iloc[-1].copy()
    period = pd.Period(month, freq="M")

    audience_bump = AUDIENCE_BUMP[audience_focus]
    latest["month"] = str(period)
    latest["month_num"] = period.month
    latest["quarter"] = period.quarter
    latest["is_peak_season"] = int(period.month in {5, 7, 8, 12})
    latest["weekend_intensity"] = weekend_intensity
    latest["tourism_pull_index"] = round(latest["tourism_pull_index"] + tourism_boost + audience_bump, 2)
    latest["lag_3"] = latest["lag_2"]
    latest["lag_2"] = latest["lag_1"]
    latest["lag_1"] = latest["current_demand_index"]
    latest["rolling_mean_3"] = round((latest["lag_1"] + latest["lag_2"] + latest["lag_3"]) / 3.0, 2)
    latest["rolling_std_3"] = round(
        float(np.std([latest["lag_1"], latest["lag_2"], latest["lag_3"]], ddof=0)),
        2,
    )
    latest["current_demand_index"] = latest["lag_1"]
    return pd.DataFrame([latest[PANEL_COLUMNS]])
