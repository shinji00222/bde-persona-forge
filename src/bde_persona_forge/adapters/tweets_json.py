from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from ..config import PersonaConfig, SourceConfig
from ..pipeline.clean import normalize_event_date
from ..schemas import RawRecord


def _load_json_items(source: SourceConfig, root_dir: Path) -> list[dict[str, Any]]:
    if source.path:
        p = Path(source.path)
        if not p.is_absolute():
            p = root_dir / p
        raw = json.loads(p.read_text(encoding="utf-8"))
    elif source.url:
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            resp = client.get(source.url)
            resp.raise_for_status()
            raw = resp.json()
    else:
        raise ValueError(f"Source '{source.id}' requires either 'url' or 'path'.")

    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in ("tweets", "posts", "data", "items", "records"):
            if isinstance(raw.get(key), list):
                return [item for item in raw[key] if isinstance(item, dict)]
    raise ValueError(f"Unsupported JSON structure in source '{source.id}'.")


def _extract_first(row: dict[str, Any], candidates: list[str | None]) -> Any:
    for key in candidates:
        if key and key in row and row[key] not in (None, ""):
            return row[key]
    return None


def fetch_tweets_json(
    persona: PersonaConfig,
    source: SourceConfig,
    root_dir: Path,
) -> Iterator[RawRecord]:
    items = _load_json_items(source, root_dir)
    yielded = 0

    for idx, row in enumerate(items):
        text = _extract_first(row, [source.text_field, "fullText", "full_text", "text", "content", "tweet"])
        if not text:
            continue
        text_str = str(text)

        date_val = _extract_first(row, [source.date_field, "createdAt", "created_at", "date", "timestamp"])
        rec_id = _extract_first(row, [source.id_field, "id", "id_str", "tweet_id"])
        if rec_id is None:
            rec_id = hashlib.sha1(f"{source.id}:{idx}:{text_str[:40]}".encode("utf-8")).hexdigest()[:12]

        is_rt = bool(row.get("isRetweet") or row.get("is_retweet") or text_str.lstrip().startswith("RT @"))
        in_reply_to = _extract_first(
            row,
            ["inReplyToId", "in_reply_to_status_id", "inReplyToUsername", "in_reply_to_user_id", "isReply"],
        )
        is_reply = bool(in_reply_to) or text_str.lstrip().startswith("@")
        context = _extract_first(row, ["replied_to_text", "parent_text", "quoted_text", "context"])
        has_reply_context = bool(context)

        norm_date = normalize_event_date(str(date_val)) if date_val is not None else None
        date_prefix = norm_date[:7] if norm_date else (str(date_val)[:7] if date_val else "undated")
        event_group = f"{source.id}:{date_prefix}"

        yield RawRecord(
            record_id=f"{source.id}:{rec_id}",
            persona_id=persona.persona_id,
            source_id=source.id,
            source_type="tweets_json",
            content_kind="social",
            event_group=event_group,
            event_date=str(date_val) if date_val is not None else None,
            text=text_str,
            context=str(context) if context is not None else None,
            is_retweet=is_rt,
            is_reply=is_reply,
            has_reply_context=has_reply_context,
            url=str(_extract_first(row, ["url", "twitterUrl", "link"]) or "") or None,
            metadata={
                k: v
                for k, v in row.items()
                if k in {"likeCount", "retweetCount", "replyCount", "viewCount", "likes", "retweets"}
                and isinstance(v, (int, float))
            },
        )
        yielded += 1
        if source.max_records is not None and yielded >= source.max_records:
            break
