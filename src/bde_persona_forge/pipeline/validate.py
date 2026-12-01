from __future__ import annotations

import re
from difflib import SequenceMatcher
from ..schemas import CleanedRecord, EpisodicMemoryCard


def _norm_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_verbatim_evidence(
    card: EpisodicMemoryCard,
    source_texts: list[str],
    min_ratio: float = 0.95,
) -> bool:
    """
    Hard gate: verifies that `card.evidence` is an exact substring (or >= 95% verbatim match)
    of at least one cleaned source document, preventing LLM paraphrasing or fabrication.
    """
    needle = _norm_for_match(card.evidence)
    if not needle:
        return False

    for raw in source_texts:
        haystack = _norm_for_match(raw)
        if needle in haystack:
            return True
        if len(haystack) >= len(needle) and min_ratio < 1.0:
            matcher = SequenceMatcher(None, needle, haystack, autojunk=False)
            match = matcher.find_longest_match(0, len(needle), 0, len(haystack))
            if match.size / len(needle) >= min_ratio:
                return True
    return False


def check_split_leakage(
    memory_records: list[CleanedRecord],
    train_records: list[CleanedRecord],
    holdout_records: list[CleanedRecord],
) -> list[str]:
    """Ensure zero overlapping event_group or doc_id across memory, train, and holdout splits."""
    errors: list[str] = []
    mem_groups = {r.event_group for r in memory_records}
    train_groups = {r.event_group for r in train_records}
    holdout_groups = {r.event_group for r in holdout_records}

    if overlap := (mem_groups & holdout_groups):
        errors.append(f"Leakage between memory_pool and holdout_pool: {sorted(overlap)}")
    if overlap := (train_groups & holdout_groups):
        errors.append(f"Leakage between train_pool and holdout_pool: {sorted(overlap)}")
    if overlap := (mem_groups & train_groups):
        errors.append(f"Leakage between memory_pool and train_pool: {sorted(overlap)}")

    mem_ids = {r.doc_id for r in memory_records}
    holdout_ids = {r.doc_id for r in holdout_records}
    if overlap := (mem_ids & holdout_ids):
        errors.append(f"Duplicate doc_id in memory_pool and holdout_pool: {len(overlap)}")

    return errors
