from __future__ import annotations

from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, Field


class SourceConfig(BaseModel):
    id: str
    type: Literal["hf_podcast", "hf_earnings", "tweets_json", "local_text"]
    enabled: bool = True

    # HuggingFace dataset fields
    dataset: str | None = None
    split: str = "train"
    config_name: str | None = None

    # Podcast matching
    match_fields: list[str] = Field(default_factory=lambda: ["guest", "title", "episode_name"])
    match_keywords: list[str] = Field(default_factory=list)
    match_patterns: list[str] = Field(
        default_factory=list,
        description="Regex patterns (case-insensitive) to match primary guest titles and avoid third-party talks.",
    )
    exclude_keywords: list[str] = Field(
        default_factory=list,
        description="Case-insensitive substrings to exclude (e.g. 'recap', 'reacts to').",
    )
    title_date_overrides: dict[str, str] = Field(
        default_factory=dict,
        description="Optional map of title substring -> YYYY-MM-DD for datasets missing publish dates.",
    )

    # Earnings matching
    ticker_field: str = "symbol"
    ticker_values: list[str] = Field(default_factory=list)

    # Tweets / JSON / generic field mapping
    url: str | None = None
    path: str | None = None
    text_field: str = "text"
    date_field: str | None = "date"
    title_field: str | None = "title"
    id_field: str | None = "id"
    speaker_field: str | None = None

    # Limits (useful for quick dry-runs)
    max_records: int | None = None
    max_scan_rows: int | None = None


class CleaningConfig(BaseModel):
    min_words_interview: int = 20
    min_words_social: int = 15
    drop_retweets: bool = True
    drop_replies_without_context: bool = True
    strip_urls: bool = True
    dedup_threshold: float = 0.85
    require_event_date: bool = False


class SplittingConfig(BaseModel):
    memory_ratio: float = 0.70
    train_ratio: float = 0.15
    holdout_ratio: float = 0.15
    prefer_recent_for_holdout: bool = True


class PersonaConfig(BaseModel):
    persona_id: str
    display_name: str
    native_language: str = Field(
        default="en",
        description="Persona native language (e.g. 'en', 'zh', 'ja'); controls BDE declaration and all exported headings.",
    )
    aliases: list[str] = Field(default_factory=list)
    sources: list[SourceConfig] = Field(default_factory=list)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    splitting: SplittingConfig = Field(default_factory=SplittingConfig)


def load_persona_config(persona_id: str, root_dir: Path) -> PersonaConfig:
    config_path = root_dir / "personas" / persona_id / "persona.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Persona config not found: {config_path}. "
            f"Copy personas/_template to personas/{persona_id} and configure it first."
        )
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return PersonaConfig.model_validate(raw)
