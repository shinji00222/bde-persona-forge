from __future__ import annotations

import hashlib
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


def fetch_hf_earnings(persona: PersonaConfig, source: SourceConfig) -> Iterator[RawRecord]:
    if not source.dataset:
        raise ValueError(f"Source '{source.id}' requires 'dataset'.")

    kwargs: dict[str, Any] = {"split": source.split, "streaming": True}
    if source.config_name:
        kwargs["name"] = source.config_name

    ds = load_dataset(source.dataset, **kwargs)
    tickers = {t.upper() for t in source.ticker_values}

    yielded = 0
    for idx, row in enumerate(ds):
        if source.max_scan_rows is not None and idx >= source.max_scan_rows:
            break

        ticker_val = _extract_first(row, [source.ticker_field, "symbol", "ticker", "company_ticker"])
        if tickers:
            if ticker_val is None or str(ticker_val).upper() not in tickers:
                continue

        text = _extract_first(row, [source.text_field, "transcript", "content", "text"])
        if not text:
            continue

        date_val = _extract_first(row, [source.date_field, "earnings_date", "date", "call_date", "report_date", "year"])
        quarter = _extract_first(row, ["quarter", "fiscal_quarter"])
        year = _extract_first(row, ["year", "fiscal_year"])
        title = _extract_first(row, [source.title_field, "title"])
        if not title:
            parts = [str(ticker_val or ""), f"{year}" if year else "", f"Q{quarter}" if quarter else ""]
            title = " ".join(p for p in parts if p).strip() or f"Earnings #{idx}"

        rec_id = _extract_first(row, [source.id_field, "id"])
        if rec_id is None:
            rec_id = hashlib.sha1(f"{source.id}:{ticker_val}:{date_val}:{idx}".encode("utf-8")).hexdigest()[:12]

        event_group = f"{source.id}:{ticker_val}:{date_val or title}"

        yield RawRecord(
            record_id=f"{source.id}:{rec_id}",
            persona_id=persona.persona_id,
            source_id=source.id,
            source_type="hf_earnings",
            content_kind="earnings",
            event_group=event_group,
            event_date=str(date_val) if date_val is not None else None,
            title=str(title),
            text=str(text),
            metadata={k: v for k, v in row.items() if k not in {source.text_field, "transcript", "content", "text"} and isinstance(v, (str, int, float, bool))},
        )
        yielded += 1
        if source.max_records is not None and yielded >= source.max_records:
            break
