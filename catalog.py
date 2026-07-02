"""Load and normalize the SHL product catalog."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import httpx

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CATALOG_CACHE_FILE = DATA_DIR / "shl_catalog.json"
CATALOG_JSON_URL = os.getenv(
    "CATALOG_JSON_URL",
    "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json",
)
CATALOG_JSON_PATH = os.getenv("CATALOG_JSON_PATH", "")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def normalize_name(text: str) -> str:
    return _normalize(text)


def test_type_from_keys(keys: List[str]) -> str:
    blob = " ".join(keys).lower()
    if "personality" in blob or "behavior" in blob:
        return "P"
    if "biodata" in blob or "situational" in blob:
        return "B"
    if "ability" in blob or "aptitude" in blob:
        return "A"
    if "knowledge" in blob or "skills" in blob:
        return "K"
    if "simulation" in blob:
        return "S"
    if "competenc" in blob:
        return "C"
    if "development" in blob or "360" in blob:
        return "D"
    return "G"


def is_individual_test(item: Dict[str, Any]) -> bool:
    """Heuristic: exclude pre-packaged job solutions (no tab flag in JSON dump)."""
    name = str(item.get("name", "")).lower()
    link = str(item.get("link", item.get("url", ""))).lower()
    if " job solution" in name or name.endswith(" solution"):
        return False
    if "/job-solution" in link:
        return False
    return True


def normalize_item(raw: Dict[str, Any]) -> Dict[str, Any]:
    keys = raw.get("keys") or []
    if not isinstance(keys, list):
        keys = []
    job_levels = raw.get("job_levels") or []
    if not isinstance(job_levels, list):
        job_levels = []
    languages = raw.get("languages") or []
    if not isinstance(languages, list):
        languages = []
    url = str(raw.get("link") or raw.get("url") or "").strip()
    test_type = str(raw.get("test_type") or "").strip() or test_type_from_keys(keys)
    return {
        "entity_id": str(raw.get("entity_id", "")),
        "name": str(raw.get("name", "")).strip(),
        "url": url,
        "description": str(raw.get("description", "")).strip(),
        "job_levels": [str(x).strip() for x in job_levels if str(x).strip()],
        "languages": [str(x).strip() for x in languages if str(x).strip()],
        "duration": str(raw.get("duration") or "").strip(),
        "remote": str(raw.get("remote", "")).strip().lower(),
        "adaptive": str(raw.get("adaptive", "")).strip().lower(),
        "keys": [str(x).strip() for x in keys if str(x).strip()],
        "test_type": test_type,
    }


def load_json_tolerant(raw_text: str) -> Any:
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    fixed: List[str] = []
    in_string = False
    escaped = False
    for ch in raw_text:
        if in_string:
            if escaped:
                fixed.append(ch)
                escaped = False
                continue
            if ch == "\\":
                fixed.append(ch)
                escaped = True
                continue
            if ch == '"':
                fixed.append(ch)
                in_string = False
                continue
            if ch == "\n":
                fixed.append("\\n")
                continue
            if ch == "\r":
                fixed.append("\\r")
                continue
            if ch == "\t":
                fixed.append("\\t")
                continue
            if ord(ch) < 32:
                fixed.append(" ")
                continue
            fixed.append(ch)
        else:
            fixed.append(ch)
            if ch == '"':
                in_string = True
    return json.loads("".join(fixed))


def parse_catalog_list(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    items = [normalize_item(x) for x in raw if isinstance(x, dict)]
    items = [x for x in items if x.get("name") and x.get("url") and is_individual_test(x)]
    deduped: Dict[str, Dict[str, Any]] = {}
    for item in items:
        deduped[_normalize(item["name"])] = item
    return list(deduped.values())


def load_local_catalog_file(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    try:
        raw = load_json_tolerant(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start < 0 or end <= start:
            return []
        try:
            raw = load_json_tolerant(text[start : end + 1])
        except json.JSONDecodeError:
            return []
    return parse_catalog_list(raw)


async def fetch_text(url: str, timeout: float = 20.0) -> str:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.text


async def load_catalog_from_url(url: str) -> List[Dict[str, Any]]:
    raw_text = await fetch_text(url)
    raw = load_json_tolerant(raw_text)
    return parse_catalog_list(raw)


def build_name_index(items: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {_normalize(item["name"]): item for item in items if item.get("name")}


def cache_catalog(items: List[Dict[str, Any]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CATALOG_CACHE_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


async def load_catalog() -> List[Dict[str, Any]]:
    if CATALOG_CACHE_FILE.exists():
        items = load_local_catalog_file(CATALOG_CACHE_FILE)
        if items:
            return items

    if CATALOG_JSON_PATH:
        items = load_local_catalog_file(Path(CATALOG_JSON_PATH))
        if items:
            return items

    try:
        return await asyncio.wait_for(load_catalog_from_url(CATALOG_JSON_URL), timeout=40.0)
    except Exception:
        return []
