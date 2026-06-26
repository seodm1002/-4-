from __future__ import annotations

import copy
import json
from pathlib import Path

from .culture_api import CultureApiClient, CultureApiError
from .utils import project_path


def _snapshot_path(config: dict, key: str) -> Path | None:
    relative_path = config["data"].get(key)
    if not relative_path:
        return None
    return project_path(relative_path)


def _load_snapshot(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_fallback_snapshot(config: dict) -> dict:
    snapshot_path = _snapshot_path(config, "fallback_snapshot_path")
    if snapshot_path is None:
        raise FileNotFoundError("fallback_snapshot_path is not configured.")
    return _load_snapshot(snapshot_path)


def load_processed_snapshot(config: dict) -> dict | None:
    snapshot_path = _snapshot_path(config, "processed_snapshot_path")
    if snapshot_path and snapshot_path.exists():
        return _load_snapshot(snapshot_path)
    return None


def load_preferred_snapshot_seed(config: dict) -> dict:
    if config["live_data"].get("prefer_processed_snapshot_if_available", False):
        processed = load_processed_snapshot(config)
        if processed:
            payload = copy.deepcopy(processed)
            payload.setdefault("source", "processed_public_data")
            payload.setdefault("api_enabled", False)
            return payload
    return copy.deepcopy(load_fallback_snapshot(config))


def get_region_snapshot(config: dict) -> dict:
    seed = load_preferred_snapshot_seed(config)
    client = CultureApiClient(timeout=config["live_data"]["timeout_seconds"])
    if not config["live_data"]["use_api_if_key_available"] or not client.enabled:
        return seed

    result = copy.deepcopy(seed)
    result["source"] = "api+fallback" if seed.get("source") == "sample_fallback" else "api+processed"
    try:
        rows = config["live_data"].get("event_rows_per_page", 20)
        facility_rows = config["live_data"].get("facility_rows_per_page", 20)
        events = client.get_period_events(from_date="20260101", to_date="20260131", rows=rows)
        facilities = client.get_region_facilities(operation="clifClhsv1", rows=facility_rows)
        libraries = client.get_region_facilities(operation="clifNtnLbrryv1", rows=facility_rows)

        result["meta"] = {
            "events_count": len(events),
            "facilities_count": len(facilities),
            "libraries_count": len(libraries),
        }
        result["api_enabled"] = True
    except CultureApiError as exc:
        result["api_error"] = str(exc)
        result["api_enabled"] = False
    except Exception as exc:
        result["api_error"] = f"Unexpected API error: {exc}"
        result["api_enabled"] = False

    return result
