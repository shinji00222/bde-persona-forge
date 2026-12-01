from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..config import SplittingConfig
from ..schemas import CleanedRecord


def _split_subset(
    records: list[CleanedRecord],
    cfg: SplittingConfig,
) -> dict[str, list[CleanedRecord]]:
    groups: dict[str, list[CleanedRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.event_group].append(rec)

    def _group_sort_key(group_id: str) -> tuple[str, int, str]:
        dates = [r.event_date for r in groups[group_id] if r.event_date]
        max_date = max(dates) if dates else "0000-00-00"
        return (max_date, len(groups[group_id]), group_id)

    ordered_groups = sorted(groups.keys(), key=_group_sort_key, reverse=cfg.prefer_recent_for_holdout)

    total_docs = len(records)
    if total_docs == 0:
        return {"memory_pool": [], "train_pool": [], "holdout_pool": []}

    target_holdout = max(1, round(total_docs * cfg.holdout_ratio)) if len(ordered_groups) >= 3 else 0
    target_train = max(1, round(total_docs * cfg.train_ratio)) if len(ordered_groups) >= 2 else 0

    buckets: dict[str, list[CleanedRecord]] = {
        "holdout_pool": [],
        "train_pool": [],
        "memory_pool": [],
    }

    for gid in ordered_groups:
        docs = groups[gid]
        if len(buckets["holdout_pool"]) < target_holdout:
            buckets["holdout_pool"].extend(docs)
        elif len(buckets["train_pool"]) < target_train:
            buckets["train_pool"].extend(docs)
        else:
            buckets["memory_pool"].extend(docs)

    return buckets


def split_by_event_group(
    records: list[CleanedRecord],
    cfg: SplittingConfig,
) -> dict[str, list[CleanedRecord]]:
    """
    Stratified leakage-free partitioning by `event_group`.
    Splits long-form content (interviews/earnings/documents) and social posts separately
    so both train and holdout contain authentic long-form interviews as well as social posts.
    """
    long_form = [r for r in records if r.content_kind != "social"]
    social = [r for r in records if r.content_kind == "social"]

    merged: dict[str, list[CleanedRecord]] = {
        "holdout_pool": [],
        "train_pool": [],
        "memory_pool": [],
    }
    for subset in (long_form, social):
        if not subset:
            continue
        part = _split_subset(subset, cfg)
        for k in merged:
            merged[k].extend(part[k])

    return merged


def run_split_file(cleaned_file: Path, splits_dir: Path, cfg: SplittingConfig) -> dict[str, int]:
    records: list[CleanedRecord] = []
    with cleaned_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(CleanedRecord.model_validate_json(line))

    buckets = split_by_event_group(records, cfg)
    splits_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, int] = {}
    for name, items in buckets.items():
        out = splits_dir / f"{name}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(item.model_dump_json() + "\n")
        summary[name] = len(items)

    (splits_dir / "split.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
