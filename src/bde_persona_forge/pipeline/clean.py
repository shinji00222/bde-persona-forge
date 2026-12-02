from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

from ..config import CleaningConfig
from ..schemas import CleanedRecord, MicroReactionRecord, RawRecord

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_NOISE_TAG_RE = re.compile(r"\[(laughter|applause|crosstalk|inaudible|music|sighs?)\]", re.IGNORECASE)
_WS_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_ISO_DATE_RE = re.compile(r"(\d{4})-(\d{1,2})(?:-(\d{1,2}))?")
_SLASH_DATE_RE = re.compile(r"(\d{4})/(\d{1,2})(?:/(\d{1,2}))?")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

_MONTH_MAP = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "may": "05", "jun": "06", "jul": "07", "aug": "08",
    "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}


def normalize_event_date(raw: str | None) -> str | None:
    """Normalize common date strings (ISO, Twitter RFC822, timestamps, etc.) into YYYY-MM-DD / YYYY-MM / YYYY."""
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None

    # ISO-like: 2024-11-09T12:34:56Z or 2024-11-09
    m = _ISO_DATE_RE.search(s)
    if m:
        y, mo, d = m.group(1), int(m.group(2)), m.group(3)
        if 1 <= mo <= 12:
            if d and 1 <= int(d) <= 31:
                return f"{y}-{mo:02d}-{int(d):02d}"
            return f"{y}-{mo:02d}"

    # Slash format: 2024/11/09
    m = _SLASH_DATE_RE.search(s)
    if m:
        y, mo, d = m.group(1), int(m.group(2)), m.group(3)
        if 1 <= mo <= 12:
            if d and 1 <= int(d) <= 31:
                return f"{y}-{mo:02d}-{int(d):02d}"
            return f"{y}-{mo:02d}"

    # Twitter RFC822: "Wed Oct 10 20:19:24 +0000 2018"
    for fmt in ("%a %b %d %H:%M:%S %z %Y", "%b %d, %Y", "%B %d, %Y", "%d %b %Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # Fuzzy month + year (e.g., "Nov 2023")
    low = s.lower()
    ym = _YEAR_RE.search(low)
    if ym:
        year = ym.group(1)
        for abbr, num in _MONTH_MAP.items():
            if re.search(rf"\b{abbr}[a-z]*\b", low):
                return f"{year}-{num}"
        return year

    return None


def clean_text(text: str, *, strip_urls: bool = True) -> str:
    """Deterministically normalize whitespace and non-verbal noise without paraphrasing."""
    t = html.unescape(text)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = _NOISE_TAG_RE.sub(" ", t)
    if strip_urls:
        t = _URL_RE.sub("", t)
    lines = [_WS_RE.sub(" ", ln).strip() for ln in t.split("\n")]
    t = "\n".join(lines)
    t = _MULTI_NL_RE.sub("\n\n", t).strip()
    return t


_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9'\u00c0-\u024f\u0400-\u04ff]+|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_MINHASH_TOKEN_RE = re.compile(r"[a-z0-9\u00c0-\u024f\u0400-\u04ff]+|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def count_words(text: str) -> int:
    # Works for Latin/accented/Cyrillic words plus CJK, Japanese kana, and Korean Hangul
    tokens = _WORD_TOKEN_RE.findall(text)
    return len(tokens)


_MERSENNE_PRIME = (1 << 61) - 1
_NUM_PERM = 64
_HASH_PARAMS = [
    (
        int.from_bytes(hashlib.sha256(f"a-{i}".encode()).digest()[:8], "big") % (_MERSENNE_PRIME - 1) + 1,
        int.from_bytes(hashlib.sha256(f"b-{i}".encode()).digest()[:8], "big") % _MERSENNE_PRIME,
    )
    for i in range(_NUM_PERM)
]


def _minhash_signature(text: str) -> tuple[int, ...]:
    words = _MINHASH_TOKEN_RE.findall(text.lower())
    shingles = (
        words
        if len(words) < 3
        else [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
    )
    if not shingles:
        return (0,) * _NUM_PERM

    hashes = [int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big") for s in set(shingles)]
    sig: list[int] = []
    for a, b in _HASH_PARAMS:
        sig.append(min((a * h + b) % _MERSENNE_PRIME for h in hashes))
    return tuple(sig)


class _SimpleLSH:
    """Zero-dependency MinHash LSH deduplicator with Jaccard verification."""

    def __init__(self, threshold: float = 0.85, bands: int = 8) -> None:
        self.threshold = threshold
        self.bands = bands
        self.rows = _NUM_PERM // bands
        self.buckets: list[dict[tuple[int, ...], list[str]]] = [defaultdict(list) for _ in range(bands)]
        self.sigs: dict[str, tuple[int, ...]] = {}

    def is_duplicate(self, sig: tuple[int, ...]) -> bool:
        candidates: set[str] = set()
        for b in range(self.bands):
            band_key = sig[b * self.rows : (b + 1) * self.rows]
            candidates.update(self.buckets[b].get(band_key, ()))
        for cid in candidates:
            other = self.sigs[cid]
            sim = sum(1 for x, y in zip(sig, other) if x == y) / _NUM_PERM
            if sim >= self.threshold:
                return True
        return False

    def insert(self, doc_id: str, sig: tuple[int, ...]) -> None:
        self.sigs[doc_id] = sig
        for b in range(self.bands):
            band_key = sig[b * self.rows : (b + 1) * self.rows]
            self.buckets[b][band_key].append(doc_id)


_EMOJI_OR_SYMBOL_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF!?！？]+")


def summarize_micro_reactions(items: list[MicroReactionRecord]) -> dict[str, object]:
    phrase_counts: Counter[str] = Counter()
    symbol_counts: Counter[str] = Counter()
    with_ctx = 0
    for it in items:
        if it.has_context:
            with_ctx += 1
        norm = it.text.strip().lower()
        if norm:
            phrase_counts[norm] += 1
        for sym in _EMOJI_OR_SYMBOL_RE.findall(it.text):
            symbol_counts[sym] += 1
    return {
        "total_micro_reactions": len(items),
        "with_context_for_eval": with_ctx,
        "without_context_for_style": len(items) - with_ctx,
        "top_phrases": phrase_counts.most_common(20),
        "top_emojis_and_symbols": symbol_counts.most_common(15),
    }


def _normalize_title_key(title: str | None) -> str:
    if not title:
        return ""
    unescaped = html.unescape(str(title)).lower()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", unescaped).strip()


def clean_records(
    records: Iterable[RawRecord],
    cfg: CleaningConfig,
) -> tuple[list[CleanedRecord], list[MicroReactionRecord], dict[str, int]]:
    stats: Counter[str] = Counter()
    cleaned: list[CleanedRecord] = []
    micro_reactions: list[MicroReactionRecord] = []
    lsh = _SimpleLSH(threshold=cfg.dedup_threshold)
    exact_hashes: set[str] = set()
    seen_titles: set[tuple[str, str]] = set()

    for rec in records:
        stats["total_raw"] += 1

        if rec.content_kind == "social" and cfg.drop_retweets and rec.is_retweet:
            stats["dropped_retweet"] += 1
            continue

        text = clean_text(rec.text, strip_urls=cfg.strip_urls)
        if not text:
            stats["dropped_empty"] += 1
            continue

        wc = count_words(text)
        norm_date = normalize_event_date(rec.event_date)
        event_group = rec.event_group
        if rec.content_kind == "social" and norm_date and len(norm_date) >= 7:
            if not re.search(r":\d{4}-\d{2}$", event_group):
                event_group = f"{rec.source_id}:{norm_date[:7]}"
        ctx_clean = clean_text(rec.context, strip_urls=cfg.strip_urls) if rec.context else None

        # Route short social micro-reactions (emoji / single symbol / terse replies) into dedicated bucket
        if rec.content_kind == "social" and wc < cfg.min_words_social:
            doc_id = hashlib.sha1(f"micro:{rec.record_id}:{text.lower()}".encode("utf-8")).hexdigest()[:16]
            micro_reactions.append(
                MicroReactionRecord(
                    doc_id=doc_id,
                    persona_id=rec.persona_id,
                    source_id=rec.source_id,
                    event_group=event_group,
                    event_date=norm_date,
                    text=text,
                    context=ctx_clean,
                    has_context=bool(ctx_clean),
                    word_count=wc,
                    url=rec.url,
                    metadata=rec.metadata,
                )
            )
            stats["routed_micro_reaction"] += 1
            continue

        if rec.content_kind == "social" and cfg.drop_replies_without_context and rec.is_reply and not rec.has_reply_context:
            stats["dropped_reply_no_context"] += 1
            continue

        min_words = cfg.min_words_social if rec.content_kind == "social" else cfg.min_words_interview
        if wc < min_words:
            stats["dropped_too_short"] += 1
            continue

        if cfg.require_event_date and not norm_date:
            stats["dropped_no_date"] += 1
            continue

        title_key = _normalize_title_key(rec.title) if rec.content_kind != "social" else ""
        if len(title_key) >= 10 and (rec.content_kind, title_key) in seen_titles:
            stats["dropped_title_dup"] += 1
            continue

        exact_h = hashlib.sha1(text.lower().encode("utf-8")).hexdigest()
        if exact_h in exact_hashes:
            stats["dropped_exact_dup"] += 1
            continue

        sig = _minhash_signature(text)
        if lsh.is_duplicate(sig):
            stats["dropped_near_dup"] += 1
            continue

        if len(title_key) >= 10:
            seen_titles.add((rec.content_kind, title_key))
        exact_hashes.add(exact_h)
        doc_id = hashlib.sha1(f"{rec.record_id}:{exact_h[:10]}".encode("utf-8")).hexdigest()[:16]
        lsh.insert(doc_id, sig)

        cleaned.append(
            CleanedRecord(
                doc_id=doc_id,
                persona_id=rec.persona_id,
                source_id=rec.source_id,
                content_kind=rec.content_kind,
                event_group=event_group,
                event_date=norm_date,
                title=rec.title,
                text=text,
                context=ctx_clean,
                word_count=wc,
                url=rec.url,
                metadata=rec.metadata,
            )
        )
        stats["kept"] += 1

    return cleaned, micro_reactions, dict(stats)


def run_clean_files(raw_dir: Path, out_file: Path, cfg: CleaningConfig) -> dict[str, int]:
    raw_records: list[RawRecord] = []
    for fp in sorted(raw_dir.glob("*.jsonl")):
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_records.append(RawRecord.model_validate_json(line))

    cleaned, micro_reactions, stats = clean_records(raw_records, cfg)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for item in cleaned:
            f.write(item.model_dump_json() + "\n")

    micro_file = out_file.parent / "micro_reactions.jsonl"
    with micro_file.open("w", encoding="utf-8") as f:
        for item in micro_reactions:
            f.write(item.model_dump_json() + "\n")

    micro_summary_file = out_file.parent / "micro_reactions.summary.json"
    micro_summary_file.write_text(
        json.dumps(summarize_micro_reactions(micro_reactions), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    stats_file = out_file.with_suffix(".stats.json")
    stats_file.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats
