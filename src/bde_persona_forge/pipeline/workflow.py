from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from ..adapters import fetch_source
from ..config import PersonaConfig
from ..schemas import CleanedRecord
from .clean import run_clean_files
from .split import run_split_file
from .validate import check_split_leakage


def resolve_data_dir(root_dir: Path, persona_id: str) -> Path:
    override = os.environ.get("BDE_FORGE_DATA_DIR")
    base = Path(override).resolve() if override else root_dir / "data"
    return base / persona_id


def fetch_corpus(
    root_dir: Path,
    data_dir: Path,
    persona: PersonaConfig,
    *,
    sources: set[str],
    log: Callable[[str], None],
) -> int:
    raw_dir = data_dir / "01-raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for source in persona.sources:
        if not source.enabled:
            log(f"[skip] {source.id} (disabled)")
            continue
        if sources and source.id not in sources:
            continue

        out_path = raw_dir / f"{source.id}.jsonl"
        log(f"[fetch] {source.id} ({source.type}) -> {out_path}")
        count = 0
        with out_path.open("w", encoding="utf-8") as output:
            for record in fetch_source(persona, source, root_dir):
                output.write(record.model_dump_json() + "\n")
                count += 1
        log(f"  saved {count} records")
        total += count
    return total


def clean_corpus(data_dir: Path, persona: PersonaConfig) -> tuple[Path, dict[str, int]]:
    raw_dir = data_dir / "01-raw"
    out_file = data_dir / "02-cleaned" / "cleaned.jsonl"
    return out_file, run_clean_files(raw_dir, out_file, persona.cleaning)


def split_corpus(data_dir: Path, persona: PersonaConfig) -> tuple[dict[str, int], list[str]]:
    cleaned_file = data_dir / "02-cleaned" / "cleaned.jsonl"
    splits_dir = data_dir / "03-splits"
    if not cleaned_file.exists():
        raise FileNotFoundError(f"Cleaned file not found: {cleaned_file}. Run `clean` first.")

    summary = run_split_file(cleaned_file, splits_dir, persona.splitting)

    def load_pool(name: str) -> list[CleanedRecord]:
        with (splits_dir / f"{name}.jsonl").open(encoding="utf-8") as pool:
            return [CleanedRecord.model_validate_json(line) for line in pool if line.strip()]

    errors = check_split_leakage(load_pool("memory_pool"), load_pool("train_pool"), load_pool("holdout_pool"))
    return summary, errors
