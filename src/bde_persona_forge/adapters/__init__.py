from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from ..config import PersonaConfig, SourceConfig
from ..schemas import RawRecord
from .hf_podcast import fetch_hf_podcast
from .hf_earnings import fetch_hf_earnings
from .tweets_json import fetch_tweets_json
from .local_text import fetch_local_text


def fetch_source(
    persona: PersonaConfig,
    source: SourceConfig,
    root_dir: Path,
) -> Iterator[RawRecord]:
    if source.type == "hf_podcast":
        yield from fetch_hf_podcast(persona, source)
    elif source.type == "hf_earnings":
        yield from fetch_hf_earnings(persona, source)
    elif source.type == "tweets_json":
        yield from fetch_tweets_json(persona, source, root_dir)
    elif source.type == "local_text":
        yield from fetch_local_text(persona, source, root_dir)
    else:
        raise ValueError(f"Unsupported source type: {source.type}")
