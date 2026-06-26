from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import load_config
from src.live_snapshot import get_region_snapshot


def test_region_snapshot_fallback(monkeypatch):
    monkeypatch.delenv("CULTURE_API_KEY", raising=False)
    config = load_config()
    config["live_data"]["prefer_processed_snapshot_if_available"] = False
    snapshot = get_region_snapshot(config)
    assert snapshot["source"] == "sample_fallback"
    assert snapshot["regions"]["Seoul"]["official_event_count"] > 0
