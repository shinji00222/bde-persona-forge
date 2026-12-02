from __future__ import annotations

import re
from difflib import SequenceMatcher
from ..schemas import (
    CleanedRecord,
    EpisodicMemoryCard,
    StanceChangeRelation,
    StanceEvidenceQuote,
)


def _norm_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_verbatim_quote(
    quote: str,
    source_texts: list[str],
    min_ratio: float = 0.95,
) -> bool:
    """
    Verify that `quote` is an exact substring (or >= `min_ratio` verbatim match)
    of at least one source text after whitespace/case normalization.
    """
    needle = _norm_for_match(quote)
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


def verify_verbatim_evidence(
    card: EpisodicMemoryCard,
    source_texts: list[str],
    min_ratio: float = 0.95,
) -> bool:
    """
    Hard gate: verifies that `card.evidence` is an exact substring (or >= 95% verbatim match)
    of at least one cleaned source document, preventing LLM paraphrasing or fabrication.
    """
    return verify_verbatim_quote(card.evidence, source_texts, min_ratio=min_ratio)


_ISO_DATE_RE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")


def parse_event_date_bounds(event_date: str | None) -> tuple[str, str] | None:
    """Parse YYYY / YYYY-MM / YYYY-MM-DD into inclusive (min_iso, max_iso) bounds."""
    if not event_date:
        return None
    m = _ISO_DATE_RE.match(event_date.strip())
    if not m:
        return None
    year, month, day = m.group(1), m.group(2), m.group(3)
    if day is not None:
        iso = f"{year}-{month}-{day}"
        return (iso, iso)
    if month is not None:
        return (f"{year}-{month}-01", f"{year}-{month}-31")
    return (f"{year}-01-01", f"{year}-12-31")


def is_strictly_earlier_date(old_date: str | None, new_date: str | None) -> bool:
    """Return True iff `old_date` is strictly earlier than `new_date` without overlap."""
    old_bounds = parse_event_date_bounds(old_date)
    new_bounds = parse_event_date_bounds(new_date)
    if old_bounds is None or new_bounds is None:
        return False
    return old_bounds[1] < new_bounds[0]


def verify_stance_change_quotes(
    quotes: list[StanceEvidenceQuote],
    cards_by_id: dict[str, EpisodicMemoryCard],
    allowed_card_ids: set[str],
    *,
    min_ratio: float = 1.0,
) -> list[StanceEvidenceQuote] | None:
    """
    Verify every {cardId, quote} entry is a verbatim quote from the cited card's `evidence`
    and belongs to `allowed_card_ids`. Returns deduplicated list if ALL pass, else None.
    """
    if not quotes:
        return None
    cleaned: list[StanceEvidenceQuote] = []
    seen: set[tuple[str, str]] = set()
    for item in quotes:
        if item.card_id not in allowed_card_ids:
            return None
        card = cards_by_id.get(item.card_id)
        if card is None:
            return None
        quote = re.sub(r"\s+", " ", item.quote).strip()
        if not quote:
            return None
        if not verify_verbatim_quote(quote, [card.evidence], min_ratio=min_ratio):
            return None
        key = (item.card_id, quote)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(StanceEvidenceQuote(card_id=item.card_id, quote=quote))
    return cleaned or None


def validate_stance_change_relation(
    relation: StanceChangeRelation,
    cards_by_id: dict[str, EpisodicMemoryCard],
    *,
    persona_id: str | None = None,
    disallowed_event_groups: set[str] | None = None,
) -> tuple[StanceChangeRelation | None, str | None]:
    """
    Validate a candidate stance change relation against card identity, split isolation,
    strict chronology, and per-card verbatim quote checks.
    """
    old_card = cards_by_id.get(relation.old_card_id)
    new_card = cards_by_id.get(relation.new_card_id)
    if relation.old_card_id == relation.new_card_id or old_card is None or new_card is None:
        return None, "invalid_pair"
    if old_card.persona_id != new_card.persona_id:
        return None, "invalid_pair"
    if persona_id is not None and old_card.persona_id != persona_id:
        return None, "invalid_pair"

    if disallowed_event_groups and (
        old_card.event_group in disallowed_event_groups
        or new_card.event_group in disallowed_event_groups
    ):
        return None, "disallowed_split"

    if not is_strictly_earlier_date(old_card.event_date, new_card.event_date):
        return None, "invalid_chronology"

    allowed_ids = {relation.old_card_id, relation.new_card_id}
    verified_change = verify_stance_change_quotes(
        relation.change_evidence,
        cards_by_id,
        allowed_ids,
        min_ratio=1.0,
    )
    if not verified_change:
        return None, "invalid_change_evidence"
    cited_ids = {q.card_id for q in verified_change}
    if not allowed_ids.issubset(cited_ids):
        return None, "invalid_change_evidence"

    verified_reason: list[StanceEvidenceQuote] | None = None
    warning: str | None = None
    if relation.reason_evidence:
        verified_reason = verify_stance_change_quotes(
            relation.reason_evidence,
            cards_by_id,
            allowed_ids,
            min_ratio=1.0,
        )
        if verified_reason is None:
            warning = "dropped_invalid_reason_evidence"

    cleaned = StanceChangeRelation(
        old_card_id=relation.old_card_id,
        new_card_id=relation.new_card_id,
        change_evidence=verified_change,
        reason_evidence=verified_reason,
    )
    return cleaned, warning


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
