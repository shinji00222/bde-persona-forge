from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

from ..config import PersonaConfig, SourceConfig
from ..schemas import RawRecord


def fetch_local_text(
    persona: PersonaConfig,
    source: SourceConfig,
    root_dir: Path,
) -> Iterator[RawRecord]:
    if not source.path:
        raise ValueError(f"Source '{source.id}' requires 'path'.")
    base = Path(source.path)
    if not base.is_absolute():
        base = root_dir / base
    if not base.exists():
        return

    yielded = 0
    for fp in sorted(base.rglob("*")):
        if not fp.is_file():
            continue
        suffix = fp.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                continue
            rec_id = hashlib.sha1(str(fp).encode("utf-8")).hexdigest()[:12]
            yield RawRecord(
                record_id=f"{source.id}:{rec_id}",
                persona_id=persona.persona_id,
                source_id=source.id,
                source_type="local_text",
                content_kind="document",
                event_group=f"{source.id}:{fp.stem}",
                title=fp.stem,
                text=text,
            )
            yielded += 1
        elif suffix == ".jsonl":
            with fp.open("r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    text = row.get(source.text_field) or row.get("text")
                    if not text:
                        continue
                    rec_id = row.get("id") or f"{fp.stem}-{idx}"
                    raw_kind = str(row.get("content_kind") or "document").strip()
                    content_kind = (
                        raw_kind
                        if raw_kind in {"interview", "earnings", "social", "document"}
                        else "document"
                    )
                    yield RawRecord(
                        record_id=f"{source.id}:{rec_id}",
                        persona_id=persona.persona_id,
                        source_id=source.id,
                        source_type="local_text",
                        content_kind=content_kind,
                        event_group=f"{source.id}:{row.get('event_group') or fp.stem}",
                        event_date=str(row["event_date"]) if row.get("event_date") else None,
                        title=str(row.get("title") or fp.stem),
                        text=str(text),
                        context=str(row["context"]) if row.get("context") else None,
                    )
                    yielded += 1
        if source.max_records is not None and yielded >= source.max_records:
            break
