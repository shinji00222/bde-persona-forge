from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from typing import Any

from datasets import load_dataset

from ..config import PersonaConfig, SourceConfig
from ..schemas import RawRecord


def _extract_first(row: dict[str, Any], candidates: list[str | None]) -> Any:
    lower_map = {k.lower(): k for k in row.keys()}
    for key in candidates:
        if not key:
            continue
        actual = key if key in row else lower_map.get(key.lower())
        if actual and row[actual] not in (None, ""):
            return row[actual]
    return None


def _matches_source_filters(
    row: dict[str, Any],
    fields: list[str],
    keywords: list[str],
    patterns: list[str],
    exclude_keywords: list[str],
) -> bool:
    lower_map = {k.lower(): k for k in row.keys()}
    haystacks: list[str] = []
    for f in fields:
        actual = f if f in row else lower_map.get(f.lower())
        if actual and row.get(actual) is not None:
            haystacks.append(str(row[actual]))
    if not haystacks:
        for k, v in row.items():
            if isinstance(v, str) and len(v) < 300:
                haystacks.append(v)

    joined_raw = " | ".join(haystacks)
    joined_low = joined_raw.lower()

    if exclude_keywords and any(ex.lower() in joined_low for ex in exclude_keywords):
        return False

    if patterns:
        return any(re.search(pat, h, re.IGNORECASE) for pat in patterns for h in haystacks)

    if keywords:
        return any(kw.lower() in joined_low for kw in keywords)

    return True


def fetch_hf_podcast(persona: PersonaConfig, source: SourceConfig) -> Iterator[RawRecord]:
    if not source.dataset:
        raise ValueError(f"Source '{source.id}' requires 'dataset'.")

    kwargs: dict[str, Any] = {"split": source.split, "streaming": True}
    if source.config_name:
        kwargs["name"] = source.config_name

    ds = load_dataset(source.dataset, **kwargs)
    keywords = source.match_keywords or [persona.display_name, *persona.aliases]

    yielded = 0
    for idx, row in enumerate(ds):
        if source.max_scan_rows is not None and idx >= source.max_scan_rows:
            break
        if not _matches_source_filters(
            row,
            source.match_fields,
            keywords,
            source.match_patterns,
            source.exclude_keywords,
        ):
            continue

        text = _extract_first(row, [source.text_field, "text", "transcript", "content"])
        if not text:
            continue
        text_str = str(text)

        title = _extract_first(row, [source.title_field, "title", "episode_name", "name"])
        date_val = _extract_first(row, [source.date_field, "published", "date", "published_at", "publish_date", "release_date"])
        if date_val is None and title and source.title_date_overrides:
            title_low = str(title).lower()
            for needle, override_date in source.title_date_overrides.items():
                if needle.lower() in title_low:
                    date_val = override_date
                    break
        rec_id = _extract_first(row, [source.id_field, "id", "episode_id", "video_id"])
        if rec_id is None:
            rec_id = hashlib.sha1(f"{source.id}:{idx}:{title}".encode("utf-8")).hexdigest()[:12]

        event_group = f"{source.id}:{title or rec_id}"
        url = _extract_first(row, ["url", "source", "link", "video_url"])

        yield RawRecord(
            record_id=f"{source.id}:{rec_id}",
            persona_id=persona.persona_id,
            source_id=source.id,
            source_type="hf_podcast",
            content_kind="interview",
            event_group=str(event_group),
            event_date=str(date_val) if date_val is not None else None,
            title=str(title) if title is not None else None,
            text=text_str,
            url=str(url) if url is not None else None,
            metadata={k: v for k, v in row.items() if k not in {source.text_field, "text", "transcript"} and isinstance(v, (str, int, float, bool))},
        )
        yielded += 1
        if source.max_records is not None and yielded >= source.max_records:
            break
