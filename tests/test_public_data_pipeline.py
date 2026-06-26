from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import load_config
from src.data_collect import load_or_create_dataset
from src.public_data_pipeline import refresh_public_data_pipeline


class FakeCultureApiClient:
    enabled = True

    def iter_period_events(self, *, from_date: str, to_date: str, rows: int, max_pages: int, service_type: str):
        month_text = f"{from_date[:4]}-{from_date[4:6]}"
        fixtures = {
            "2026-04": [
                {"title": "서울 봄 전시", "place": "서울특별시 종로구", "startDate": "2026-04-05"},
                {"title": "부산 바다 축제", "place": "부산광역시 해운대구", "startDate": "2026-04-12"},
                {"title": "제주 가족 체험", "place": "제주특별자치도 제주시", "startDate": "2026-04-19"},
            ],
            "2026-05": [
                {"title": "전남 야간 콘서트", "place": "전라남도 목포시", "startDate": "2026-05-09"},
                {"title": "강원 로컬 페스티벌", "place": "강원특별자치도 강릉시", "startDate": "2026-05-13"},
                {"title": "전북 청년 전시", "place": "전북특별자치도 전주시", "startDate": "2026-05-21"},
            ],
        }
        items = fixtures.get(month_text, [])
        if service_type == "A":
            return items[:2]
        if service_type == "B":
            return items[1:2]
        if service_type == "C":
            return items[2:]
        return []

    def iter_region_facilities(self, *, operation: str, rows: int, max_pages: int):
        fixtures = {
            "clifClhsv1": [
                {"fcltyNm": "서울 문화의집", "rdnmadr": "서울특별시 마포구"},
                {"fcltyNm": "부산 문화의집", "rdnmadr": "부산광역시 수영구"},
                {"fcltyNm": "전남 문화의집", "rdnmadr": "전라남도 순천시"},
            ],
            "clifNtnLbrryv1": [
                {"fcltyNm": "제주 국립도서관", "rdnmadr": "제주특별자치도 제주시"},
                {"fcltyNm": "강원 국립도서관", "rdnmadr": "강원특별자치도 춘천시"},
            ],
        }
        return fixtures.get(operation, [])


def test_refresh_public_data_pipeline():
    temp_root = ROOT_DIR / "tests" / "_tmp_public_data"
    if temp_root.exists():
        shutil.rmtree(temp_root)

    config = copy.deepcopy(load_config())
    config["data"]["raw_bundle_path"] = "tests/_tmp_public_data/raw/culture_api_bundle.json"
    config["data"]["processed_snapshot_path"] = "tests/_tmp_public_data/processed/culture_region_snapshot_live.json"
    config["data"]["processed_event_signals_path"] = "tests/_tmp_public_data/processed/culture_event_signals.csv"
    config["data"]["processed_dataset_path"] = "tests/_tmp_public_data/processed/topoculture_panel_live.csv"
    config["data"]["sample_dataset_path"] = "tests/_tmp_public_data/sample/topoculture_panel.csv"
    config["live_data"]["collection_months"] = 2

    summary = refresh_public_data_pipeline(config, client=FakeCultureApiClient())

    raw_bundle_path = Path(summary["raw_bundle"])
    processed_snapshot_path = Path(summary["processed_snapshot"])
    processed_dataset_path = Path(summary["processed_dataset"])
    event_signal_path = Path(summary["event_signals"])
    data_quality_report_path = Path(summary["data_quality_report"])

    assert raw_bundle_path.exists()
    assert processed_snapshot_path.exists()
    assert processed_dataset_path.exists()
    assert event_signal_path.exists()
    assert data_quality_report_path.exists()
    assert summary["backend"] in {
        "lag_residual_extra_trees",
        "extra_trees",
        "xgboost",
        "gradient_boosting",
        "linear_regression",
    }

    snapshot = json.loads(processed_snapshot_path.read_text(encoding="utf-8"))
    quality_report = json.loads(data_quality_report_path.read_text(encoding="utf-8"))
    assert snapshot["source"] == "processed_public_data"
    assert snapshot["regions"]["Jeonnam"]["official_event_count"] > 0
    assert snapshot["regions"]["Seoul"]["official_facility_count"] > 0
    assert quality_report["event_match_rate"] > 0
    assert quality_report["facility_match_rate"] > 0
    assert "events" in quality_report["top_unmatched_examples"]

    dataset = load_or_create_dataset(config)
    assert not dataset.empty
    assert {"official_event_count", "official_facility_count", "official_library_count"}.issubset(dataset.columns)

    shutil.rmtree(temp_root)
