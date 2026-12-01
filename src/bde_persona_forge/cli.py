from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .adapters import fetch_source
from .config import load_persona_config
from .llm import OpenAICompatClient, load_dotenv_file
from .pipeline.clean import run_clean_files
from .pipeline.export import run_export_pipeline
from .pipeline.extract import run_extract_pipeline
from .pipeline.split import run_split_file
from .pipeline.validate import check_split_leakage
from .schemas import CleanedRecord
from .web.server import serve_ui


def _resolve_root(root_arg: str | None) -> Path:
    if root_arg:
        return Path(root_arg).resolve()
    return Path.cwd().resolve()


def _resolve_data_dir(root_dir: Path, persona_id: str) -> Path:
    override = os.environ.get("BDE_FORGE_DATA_DIR")
    base = Path(override).resolve() if override else (root_dir / "data")
    return base / persona_id


def cmd_fetch(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona = load_persona_config(args.persona, root_dir)
    raw_dir = _resolve_data_dir(root_dir, persona.persona_id) / "01-raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    selected = set(args.source) if args.source else None
    total = 0

    for src in persona.sources:
        if not src.enabled:
            print(f"[skip] {src.id} (disabled)")
            continue
        if selected and src.id not in selected:
            continue

        out_path = raw_dir / f"{src.id}.jsonl"
        count = 0
        print(f"[fetch] {src.id} ({src.type}) -> {out_path}")
        with out_path.open("w", encoding="utf-8") as f:
            for rec in fetch_source(persona, src, root_dir):
                f.write(rec.model_dump_json() + "\n")
                count += 1
        print(f"  saved {count} records")
        total += count

    print(f"[done] total raw records saved: {total}")
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = _resolve_data_dir(root_dir, persona.persona_id)
    raw_dir = data_dir / "01-raw"
    out_file = data_dir / "02-cleaned" / "cleaned.jsonl"

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}. Run `fetch` first.")

    stats = run_clean_files(raw_dir, out_file, persona.cleaning)
    print(f"[clean] output -> {out_file}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = _resolve_data_dir(root_dir, persona.persona_id)
    cleaned_file = data_dir / "02-cleaned" / "cleaned.jsonl"
    splits_dir = data_dir / "03-splits"

    if not cleaned_file.exists():
        raise FileNotFoundError(f"Cleaned file not found: {cleaned_file}. Run `clean` first.")

    summary = run_split_file(cleaned_file, splits_dir, persona.splitting)

    def _load(name: str) -> list[CleanedRecord]:
        p = splits_dir / f"{name}.jsonl"
        return [CleanedRecord.model_validate_json(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    errors = check_split_leakage(_load("memory_pool"), _load("train_pool"), _load("holdout_pool"))
    if errors:
        print("[ERROR] Leakage detected:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"[split] leakage check PASSED -> {splits_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    load_dotenv_file(root_dir)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = _resolve_data_dir(root_dir, persona.persona_id)

    llm = OpenAICompatClient(
        base_url=args.base_url,
        model=args.model,
    )
    report = run_extract_pipeline(
        data_dir,
        persona,
        llm,
        stage=args.stage,
        max_docs=args.max_docs,
        max_chunks=args.max_chunks,
    )
    print(f"[extract] finished stage={args.stage} -> {data_dir / '04-extracted'}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = _resolve_data_dir(root_dir, persona.persona_id)
    dsh_dir = Path(args.dsh_memories_dir).resolve() if args.dsh_memories_dir else None

    summary = run_export_pipeline(data_dir, persona, dsh_memories_dir=dsh_dir)
    print("[export] done:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    serve_ui(root_dir, host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    data_dir = _resolve_data_dir(root_dir, args.persona)
    cleaned_file = data_dir / "02-cleaned" / "cleaned.jsonl"
    if not cleaned_file.exists():
        print(f"No cleaned dataset found at {cleaned_file}")
        return 1

    by_source: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    years: Counter[str] = Counter()
    total_words = 0
    total_docs = 0

    with cleaned_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = CleanedRecord.model_validate_json(line)
            total_docs += 1
            total_words += rec.word_count
            by_source[rec.source_id] += 1
            by_kind[rec.content_kind] += 1
            years[rec.event_date[:4] if rec.event_date else "undated"] += 1

    report = {
        "persona_id": args.persona,
        "total_docs": total_docs,
        "total_words": total_words,
        "by_source": dict(by_source),
        "by_kind": dict(by_kind),
        "by_year": dict(sorted(years.items())),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bde-forge", description="BDE Persona Twin Corpus Pipeline")
    parser.add_argument("--root", default=None, help="Project root directory (defaults to CWD).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Stream-fetch configured data sources for a persona.")
    p_fetch.add_argument("--persona", required=True, help="Persona ID under personas/<id>/persona.yaml")
    p_fetch.add_argument("--source", action="append", help="Optional specific source id(s) to fetch.")
    p_fetch.set_defaults(func=cmd_fetch)

    p_clean = sub.add_parser("clean", help="Run deterministic cleaning & MinHash deduplication.")
    p_clean.add_argument("--persona", required=True)
    p_clean.set_defaults(func=cmd_clean)

    p_split = sub.add_parser("split", help="Run leakage-free event_group splitting into memory/train/holdout.")
    p_split.add_argument("--persona", required=True)
    p_split.set_defaults(func=cmd_split)

    p_extract = sub.add_parser("extract", help="Run LLM extraction (DeepSeek / OpenAI-compatible) for BDES core, episodic memories, and eval QA.")
    p_extract.add_argument("--persona", required=True)
    p_extract.add_argument("--stage", choices=["memories", "bde", "eval", "all"], default="all")
    p_extract.add_argument("--max-docs", type=int, default=None, help="Limit documents per split (great for low-cost dry-run).")
    p_extract.add_argument("--max-chunks", type=int, default=None, help="Limit total LLM chunks per split.")
    p_extract.add_argument("--base-url", default=None, help="Override LLM_BASE_URL (default: https://api.deepseek.com/v1).")
    p_extract.add_argument("--model", default=None, help="Override LLM_MODEL (default: deepseek-chat).")
    p_extract.set_defaults(func=cmd_extract)

    p_export = sub.add_parser("export", help="Export BDES system prompt, Markdown episodic memories, and train/holdout eval files.")
    p_export.add_argument("--persona", required=True)
    p_export.add_argument(
        "--dsh-memories-dir",
        default=None,
        help="Optional target directory to sync exported Markdown memories directly into dsh-persona-continuity.",
    )
    p_export.set_defaults(func=cmd_export)

    p_stats = sub.add_parser("stats", help="Show summary statistics for cleaned corpus.")
    p_stats.add_argument("--persona", required=True)
    p_stats.set_defaults(func=cmd_stats)

    p_ui = sub.add_parser("ui", help="Launch local web GUI workbench.")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    p_ui.set_defaults(func=cmd_ui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
