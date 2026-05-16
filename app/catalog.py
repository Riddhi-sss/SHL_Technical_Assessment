from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

KEY_TO_LETTER = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}
LETTER_ORDER = "ABCDEKPS"

DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "data" / "shl_product_catalog.json"
FALLBACK_CATALOG = Path(__file__).resolve().parents[1] / "shl_product_catalog.json"


@dataclass(frozen=True)
class Assessment:
    entity_id: str
    name: str
    url: str
    description: str
    keys: tuple[str, ...]
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    duration: str
    remote: str
    adaptive: str

    @property
    def test_type(self) -> str:
        letters = []
        for letter in LETTER_ORDER:
            for key in self.keys:
                if KEY_TO_LETTER.get(key) == letter and letter not in letters:
                    letters.append(letter)
        return ",".join(letters)

    @property
    def search_text(self) -> str:
        parts = [
            self.name,
            self.description,
            " ".join(self.keys),
            " ".join(self.job_levels),
            " ".join(self.languages),
            self.duration,
        ]
        return " ".join(p for p in parts if p).lower()


def _repair_catalog_text(text: str) -> str:
    text = re.sub(
        r'"name":\s*"([^"]*)\n\s*([^"]*)"',
        lambda m: f'"name": "{m.group(1).strip()} {m.group(2).strip()}"',
        text,
    )
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)


def _load_raw(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(_repair_catalog_text(text))


class Catalog:
    def __init__(self, path: Path | None = None) -> None:
        catalog_path = path or DEFAULT_CATALOG
        if not catalog_path.exists():
            catalog_path = FALLBACK_CATALOG
        raw_items = _load_raw(catalog_path)
        self._by_name: dict[str, Assessment] = {}
        self._by_url: dict[str, Assessment] = {}
        self.items: list[Assessment] = []
        for row in raw_items:
            item = Assessment(
                entity_id=str(row.get("entity_id", "")),
                name=row["name"].strip(),
                url=row["link"].strip(),
                description=(row.get("description") or "").strip(),
                keys=tuple(row.get("keys") or []),
                job_levels=tuple(row.get("job_levels") or []),
                languages=tuple(row.get("languages") or []),
                duration=(row.get("duration") or "").strip(),
                remote=(row.get("remote") or "").strip(),
                adaptive=(row.get("adaptive") or "").strip(),
            )
            if self._is_job_solution(item):
                continue
            self.items.append(item)
            self._by_name[item.name.lower()] = item
            self._by_url[item.url.lower()] = item

    @staticmethod
    def _is_job_solution(item: Assessment) -> bool:
        name = item.name.lower()
        if name.endswith(" solution") and "report" not in name:
            return True
        return False

    def get_by_name(self, name: str) -> Assessment | None:
        return self._by_name.get(name.strip().lower())

    def resolve_names(self, names: list[str]) -> list[Assessment]:
        resolved: list[Assessment] = []
        seen: set[str] = set()
        for name in names:
            item = self.get_by_name(name)
            if not item:
                item = self._fuzzy_match(name)
            if item and item.name.lower() not in seen:
                resolved.append(item)
                seen.add(item.name.lower())
        return resolved

    def _fuzzy_match(self, query: str) -> Assessment | None:
        q = query.strip().lower()
        if not q:
            return None
        for item in self.items:
            if q in item.name.lower() or item.name.lower() in q:
                return item
        tokens = set(re.findall(r"[a-z0-9+]+", q))
        best: Assessment | None = None
        best_score = 0
        for item in self.items:
            name_tokens = set(re.findall(r"[a-z0-9+]+", item.name.lower()))
            score = len(tokens & name_tokens)
            if score > best_score:
                best_score = score
                best = item
        return best if best_score >= 2 else None

    def get_by_url(self, url: str) -> Assessment | None:
        return self._by_url.get(url.strip().lower())

    def validate_urls(self, urls: list[str]) -> bool:
        return all(url.strip().lower() in self._by_url for url in urls)
