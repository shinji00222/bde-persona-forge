from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .config import load_persona_config
from .llm import OpenAICompatClient, load_dotenv_file
from .pipeline.batch import BATCH_STAGES, bundle_for_dsh, discover_persona_ids, run_batch_pipeline
from .pipeline.export import run_export_pipeline
from .pipeline.extract import run_extract_pipeline
from .pipeline.media_ingest import DEFAULT_WSL_PYTHON, run_media_ingest
from .pipeline.workflow import clean_corpus, fetch_corpus, resolve_data_dir, split_corpus
from .schemas import CleanedRecord
from .web.server import serve_ui


def _resolve_root(root_arg: str | None) -> Path:
    if root_arg:
        return Path(root_arg).resolve()
    return Path.cwd().resolve()


def cmd_fetch(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = resolve_data_dir(root_dir, persona.persona_id)
    total = fetch_corpus(root_dir, data_dir, persona, sources=set(args.source or []), log=print)

    print(f"[done] total raw records saved: {total}")
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = resolve_data_dir(root_dir, persona.persona_id)
    raw_dir = data_dir / "01-raw"
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}. Run `fetch` first.")
    out_file, stats = clean_corpus(data_dir, persona)
    print(f"[clean] output -> {out_file}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = resolve_data_dir(root_dir, persona.persona_id)
    summary, errors = split_corpus(data_dir, persona)
    if errors:
        print("[ERROR] Leakage detected:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"[split] leakage check PASSED -> {data_dir / '03-splits'}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    load_dotenv_file(root_dir)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = resolve_data_dir(root_dir, persona.persona_id)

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
        max_eval_items=args.max_eval_items,
        min_contrast=args.min_contrast,
    )
    print(f"[extract] finished stage={args.stage} -> {data_dir / '04-extracted'}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = resolve_data_dir(root_dir, persona.persona_id)
    dsh_dir = Path(args.dsh_memories_dir).resolve() if args.dsh_memories_dir else None

    summary = run_export_pipeline(data_dir, persona, dsh_memories_dir=dsh_dir)
    print("[export] done:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    serve_ui(root_dir, host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def _resolve_persona_selection(args: argparse.Namespace, root_dir: Path) -> list[str]:
    if getattr(args, "personas", None):
        return [p.strip() for p in str(args.personas).split(",") if p.strip()]
    return discover_persona_ids(root_dir, prefix=getattr(args, "prefix", None))


def cmd_ingest_media(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona = load_persona_config(args.persona, root_dir)
    data_dir = resolve_data_dir(root_dir, persona.persona_id)
    manifest_path = Path(args.manifest).resolve() if args.manifest else None
    report = run_media_ingest(
        root_dir=root_dir,
        data_dir=data_dir,
        persona_id=persona.persona_id,
        display_name=persona.display_name,
        aliases=persona.aliases,
        manifest_path=manifest_path,
        runtime=args.runtime,
        media_python=args.media_python,
        wsl_python=args.wsl_python,
        force=args.force,
        skip_download=args.skip_download,
        skip_asr=args.skip_asr,
        log=print,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_bundle_dsh(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona_ids = _resolve_persona_selection(args, root_dir)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (root_dir / out_dir).resolve()
    report = bundle_for_dsh(root_dir, persona_ids, out_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_batch_run(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    persona_ids = _resolve_persona_selection(args, root_dir)
    stages = [s.strip() for s in str(args.stages).split(",") if s.strip()]
    bundle_dir = Path(args.bundle_dir).resolve() if args.bundle_dir else None
    report = run_batch_pipeline(
        root_dir=root_dir,
        persona_ids=persona_ids,
        stages=stages,
        max_docs=args.max_docs,
        max_chunks=args.max_chunks,
        base_url=args.base_url,
        model=args.model,
        runtime=args.runtime,
        media_python=args.media_python,
        wsl_python=args.wsl_python,
        force=args.force,
        skip_download=args.skip_download,
        skip_asr=args.skip_asr,
        bundle_dir=bundle_dir,
        log=print,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    has_err = any(r.get("status") == "error" for r in report.get("results", []))
    return 1 if has_err else 0


def cmd_stats(args: argparse.Namespace) -> int:
    root_dir = _resolve_root(args.root)
    data_dir = resolve_data_dir(root_dir, args.persona)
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
    p_extract.add_argument(
        "--stage",
        choices=["memories", "stance_changes", "bde", "eval", "all"],
        default="all",
    )
    p_extract.add_argument("--max-docs", type=int, default=None, help="Limit documents per split (great for low-cost dry-run).")
    p_extract.add_argument("--max-chunks", type=int, default=None, help="Limit total LLM chunks per split.")
    p_extract.add_argument("--max-eval-items", type=int, default=None, help="Curate train/holdout to top-N highest-signal dilemma/contrast QA items.")
    p_extract.add_argument("--min-contrast", type=int, default=None, choices=[1, 2, 3, 4, 5], help="Filter out generic eval QA items below this 1-5 contrast score.")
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

    p_ingest = sub.add_parser(
        "ingest-media",
        help="Zero-token audio/subtitle/transcript ingestion via FunASR + CAM++ into 00-local-sources/media.jsonl.",
    )
    p_ingest.add_argument("--persona", required=True)
    p_ingest.add_argument("--manifest", default=None, help="Optional path to media_sources.yaml")
    p_ingest.add_argument("--runtime", choices=["auto", "local", "wsl"], default="auto")
    p_ingest.add_argument("--media-python", default=None, help="Python executable for local [media] runtime.")
    p_ingest.add_argument("--wsl-python", default=DEFAULT_WSL_PYTHON, help="Python executable inside WSL when --runtime wsl.")
    p_ingest.add_argument("--force", action="store_true")
    p_ingest.add_argument("--skip-download", action="store_true")
    p_ingest.add_argument("--skip-asr", action="store_true", help="Reuse existing transcripts/subtitles without calling ASR.")
    p_ingest.set_defaults(func=cmd_ingest_media)

    p_bundle = sub.add_parser(
        "bundle-dsh",
        help="Assemble multiple personas' 05-exports into one parent folder for DSH batch mount.",
    )
    p_bundle.add_argument("--personas", default=None, help="Comma-separated persona IDs (defaults to all discovered).")
    p_bundle.add_argument("--all", action="store_true", help="Include all discovered personas under personas/.")
    p_bundle.add_argument("--prefix", default=None, help="Filter discovered persona IDs by prefix (e.g. dr-).")
    p_bundle.add_argument("--out", default="outputs/dsh-batch", help="Target parent directory for DSH batch mount.")
    p_bundle.set_defaults(func=cmd_bundle_dsh)

    p_batch = sub.add_parser(
        "batch-run",
        help="Run pipeline stages across multiple personas and optionally bundle for DSH.",
    )
    p_batch.add_argument("--personas", default=None, help="Comma-separated persona IDs (defaults to all discovered).")
    p_batch.add_argument("--all", action="store_true")
    p_batch.add_argument("--prefix", default=None, help="Filter discovered persona IDs by prefix (e.g. dr-).")
    p_batch.add_argument(
        "--stages",
        default="fetch,clean,split",
        help=f"Comma-separated stages from: {','.join(BATCH_STAGES)}",
    )
    p_batch.add_argument("--max-docs", type=int, default=None)
    p_batch.add_argument("--max-chunks", type=int, default=None)
    p_batch.add_argument("--base-url", default=None)
    p_batch.add_argument("--model", default=None)
    p_batch.add_argument("--runtime", choices=["auto", "local", "wsl"], default="auto")
    p_batch.add_argument("--media-python", default=None)
    p_batch.add_argument("--wsl-python", default=DEFAULT_WSL_PYTHON)
    p_batch.add_argument("--force", action="store_true")
    p_batch.add_argument("--skip-download", action="store_true")
    p_batch.add_argument("--skip-asr", action="store_true")
    p_batch.add_argument("--bundle-dir", default=None, help="Optional DSH batch mount folder after export.")
    p_batch.set_defaults(func=cmd_batch_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
