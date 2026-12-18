"""Glossary management for consistent drama names, locations, titles, and terms."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GLOSSARY_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("character", "Character Name"),
    ("location", "Location"),
    ("title", "Title"),
    ("family", "Family Relationship"),
    ("terminology", "Special Terminology"),
)

_CATEGORY_LABEL_BY_KEY: dict[str, str] = dict(GLOSSARY_CATEGORIES)
_CATEGORY_KEY_BY_LABEL: dict[str, str] = {
    label.lower(): key for key, label in GLOSSARY_CATEGORIES
}


def normalize_category(category: str) -> str:
    """Normalize category keys or UI display labels into canonical glossary category keys."""
    raw = (category or "").strip().lower()
    if raw in _CATEGORY_LABEL_BY_KEY:
        return raw
    if raw in _CATEGORY_KEY_BY_LABEL:
        return _CATEGORY_KEY_BY_LABEL[raw]
    aliases = {
        "character names": "character",
        "characters": "character",
        "name": "character",
        "names": "character",
        "locations": "location",
        "place": "location",
        "places": "location",
        "titles": "title",
        "family relationships": "family",
        "relationship": "family",
        "relationships": "family",
        "term": "terminology",
        "terms": "terminology",
        "special terms": "terminology",
    }
    return aliases.get(raw, "terminology")


def category_label(category: str) -> str:
    """Return human-readable label for a glossary category key."""
    return _CATEGORY_LABEL_BY_KEY.get(normalize_category(category), "Special Terminology")


@dataclass(slots=True)
class GlossaryEntry:
    """Single source-to-Khmer consistency mapping entry."""

    source_term: str
    target_term: str
    category: str = "character"
    notes: str = ""
    case_sensitive: bool = False
    project_id: int | None = None
    id: int | None = None

    def __post_init__(self) -> None:
        self.category = normalize_category(self.category)
        self.source_term = self.source_term.strip()
        self.target_term = self.target_term.strip()
        self.notes = self.notes.strip()


def match_glossary_for_text(entries: list[GlossaryEntry], text: str) -> list[GlossaryEntry]:
    """Return glossary entries whose source term appears in `text` (preserving order)."""
    if not entries or not text:
        return []
    matched: list[GlossaryEntry] = []
    seen_terms: set[tuple[str, str]] = set()
    lowered_text = text.lower()
    for entry in entries:
        if not entry.source_term or not entry.target_term:
            continue
        found = (
            entry.source_term in text
            if entry.case_sensitive
            else entry.source_term.lower() in lowered_text
        )
        if not found:
            continue
        dedup_key = (entry.category, entry.source_term)
        if dedup_key in seen_terms:
            continue
        seen_terms.add(dedup_key)
        matched.append(entry)
    return matched


def compute_glossary_hash(entries: list[GlossaryEntry]) -> str:
    """Return a deterministic SHA-256 hash of active glossary mappings for cache keys."""
    normalized = sorted(
        (entry.category, entry.source_term, entry.target_term)
        for entry in entries
        if entry.source_term and entry.target_term
    )
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def format_glossary_prompt_block(entries: list[GlossaryEntry]) -> str:
    """Format glossary entries grouped cleanly by category for LLM prompt injection."""
    valid = [e for e in entries if e.source_term and e.target_term]
    if not valid:
        return ""

    grouped: dict[str, list[GlossaryEntry]] = {k: [] for k, _ in GLOSSARY_CATEGORIES}
    for entry in valid:
        grouped.setdefault(entry.category, []).append(entry)

    lines: list[str] = ["Mandatory Glossary (use these exact Khmer translations consistently):"]
    for key, label in GLOSSARY_CATEGORIES:
        bucket = grouped.get(key) or []
        if not bucket:
            continue
        lines.append(f"[{label}]")
        for entry in bucket:
            note_suffix = f" ({entry.notes})" if entry.notes else ""
            lines.append(f"- {entry.source_term} -> {entry.target_term}{note_suffix}")
    return "\n".join(lines)


def export_glossary_json(entries: list[GlossaryEntry], output_path: str | Path) -> Path:
    """Save glossary entries as portable UTF-8 JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: list[dict[str, Any]] = [
        {
            "category": e.category,
            "source_term": e.source_term,
            "target_term": e.target_term,
            "notes": e.notes,
            "case_sensitive": e.case_sensitive,
        }
        for e in entries
        if e.source_term and e.target_term
    ]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def import_glossary_json(
    input_path: str | Path,
    project_id: int | None = None,
) -> list[GlossaryEntry]:
    """Load glossary entries from a UTF-8 JSON file."""
    path = Path(input_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Glossary JSON must be a list of entry objects.")
    imported: list[GlossaryEntry] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        src = str(item.get("source_term", "") or "").strip()
        tgt = str(item.get("target_term", "") or "").strip()
        if not src or not tgt:
            continue
        imported.append(
            GlossaryEntry(
                category=str(item.get("category", "terminology")),
                source_term=src,
                target_term=tgt,
                notes=str(item.get("notes", "") or ""),
                case_sensitive=bool(item.get("case_sensitive", False)),
                project_id=project_id,
            )
        )
    return imported
