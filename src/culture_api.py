from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable
from xml.etree import ElementTree

import requests


class CultureApiError(RuntimeError):
    pass


@dataclass
class CultureApiClient:
    service_key: str | None = None
    timeout: int = 20

    CULTUREINFO_BASE_URL = "https://apis.data.go.kr/B553457/cultureinfo"
    FACILITY_BASE_URL = "http://apis.data.go.kr/B553457/rgnCltrFcltExmnv1"

    def __post_init__(self) -> None:
        self.service_key = self.service_key or os.getenv("CULTURE_API_KEY")
        self.session = requests.Session()

    @property
    def enabled(self) -> bool:
        return bool(self.service_key)

    def _require_key(self) -> str:
        if not self.service_key:
            raise CultureApiError("CULTURE_API_KEY is not configured.")
        return self.service_key

    def _xml_request(self, url: str, params: dict[str, Any]) -> ElementTree.Element:
        request_params = {"serviceKey": self._require_key(), **params}
        response = self.session.get(url, params=request_params, timeout=self.timeout)
        response.raise_for_status()
        try:
            root = ElementTree.fromstring(response.text)
        except ElementTree.ParseError as exc:
            raise CultureApiError("Invalid XML response from culture API.") from exc

        result_code = self._find_text(root, ("resultCode", "returnReasonCode", "code"))
        result_msg = self._find_text(root, ("resultMsg", "returnAuthMsg", "message"))
        if result_code and result_code not in {"00", "0", "INFO-000"}:
            raise CultureApiError(f"Culture API error {result_code}: {result_msg or 'unknown error'}")
        return root

    @staticmethod
    def _find_text(root: ElementTree.Element, tags: Iterable[str]) -> str:
        for tag in tags:
            node = root.find(f".//{tag}")
            if node is not None and node.text:
                return node.text.strip()
        return ""

    @staticmethod
    def _extract_items(root: ElementTree.Element) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for item in root.findall(".//item"):
            row = {child.tag: (child.text or "").strip() for child in item}
            if row:
                items.append(row)
        return items

    def get_period_events(
        self,
        *,
        from_date: str,
        to_date: str,
        rows: int = 50,
        page: int = 1,
        keyword: str = "",
        service_type: str = "A",
    ) -> list[dict[str, Any]]:
        root = self._xml_request(
            f"{self.CULTUREINFO_BASE_URL}/period2",
            {
                "from": from_date,
                "to": to_date,
                "PageNo": page,
                "numOfrows": rows,
                "cPage": page,
                "rows": rows,
                "place": "",
                "gpsxfrom": "",
                "gpsyfrom": "",
                "gpsxto": "",
                "gpsyto": "",
                "keyword": keyword,
                "sortStdr": 1,
                "serviceTp": service_type,
            },
        )
        return self._extract_items(root)

    def iter_period_events(
        self,
        *,
        from_date: str,
        to_date: str,
        rows: int = 50,
        max_pages: int = 3,
        keyword: str = "",
        service_type: str = "A",
    ) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            items = self.get_period_events(
                from_date=from_date,
                to_date=to_date,
                rows=rows,
                page=page,
                keyword=keyword,
                service_type=service_type,
            )
            if not items:
                break
            collected.extend(items)
            if len(items) < rows:
                break
        return collected

    def get_region_facilities(self, *, operation: str, rows: int = 100, page: int = 1) -> list[dict[str, Any]]:
        root = self._xml_request(
            f"{self.FACILITY_BASE_URL}/{operation}",
            {
                "numOfRows": rows,
                "pageNo": page,
            },
        )
        return self._extract_items(root)

    def iter_region_facilities(self, *, operation: str, rows: int = 100, max_pages: int = 3) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            items = self.get_region_facilities(operation=operation, rows=rows, page=page)
            if not items:
                break
            collected.extend(items)
            if len(items) < rows:
                break
        return collected
