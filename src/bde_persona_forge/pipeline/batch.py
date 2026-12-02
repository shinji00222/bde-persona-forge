"""Batch pipeline runner & DSH batch-mount bundler for multiple persona recipes."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

from ..config import load_persona_config
from ..llm import OpenAICompatClient, load_dotenv_file
from .export import run_export_pipeline
from .extract import run_extract_pipeline
from .media_ingest import DEFAULT_WSL_PYTHON, run_media_ingest
from .workflow import clean_corpus, fetch_corpus, resolve_data_dir, split_corpus

BATCH_STAGES = ("ingest-media", "fetch", "clean", "split", "extract", "export")


def discover_persona_ids(root_dir: Path, prefix: str | None = None) -> list[str]:
    """Scan `personas/*/persona.yaml` (skipping `_template`) and return sorted persona IDs."""
    personas_dir = root_dir / "personas"
    if not personas_dir.exists():
        return []
    ids: list[str] = []
    for child in sorted(personas_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("_"):
            continue
        if not (child / "persona.yaml").exists():
            continue
        if prefix and not child.name.startswith(prefix):
            continue
        ids.append(child.name)
    return ids


def bundle_for_dsh(
    root_dir: Path,
    persona_ids: list[str],
    out_dir: Path,
    *,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Assemble `<out_dir>/<persona_id>/` folders compatible with DSH `TwinStorage.mountTwinsUnder`."""
    target_root = out_dir.resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    bundled: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []

    for pid in persona_ids:
        data_dir = resolve_data_dir(root_dir, pid)
        export_dir = data_dir / "05-exports"
        if not export_dir.exists():
            skipped.append({"persona_id": pid, "reason": "missing 05-exports"})
            continue
        has_bde = (export_dir / "core" / "bde.md").exists() or (export_dir / "system_prompt_bde.md").exists()
        if not has_bde:
            skipped.append({"persona_id": pid, "reason": "missing core/bde.md or system_prompt_bde.md"})
            continue

        dest = target_root / pid
        if dest.exists() and overwrite:
            shutil.rmtree(dest)
        shutil.copytree(export_dir, dest, dirs_exist_ok=True)
        (dest / "core" / "history").mkdir(parents=True, exist_ok=True)
        (dest / "memories").mkdir(parents=True, exist_ok=True)
        bundled.append({"persona_id": pid, "dir": str(dest)})

    return {
        "out_dir": str(target_root),
        "bundled": bundled,
        "skipped": skipped,
    }


def run_batch_pipeline(
    *,
    root_dir: Path,
    persona_ids: list[str],
    stages: list[str],
    max_docs: int | None = None,
    max_chunks: int | None = None,
    base_url: str | None = None,
    model: str | None = None,
    runtime: str = "auto",
    media_python: str | None = None,
    wsl_python: str = DEFAULT_WSL_PYTHON,
    force: bool = False,
    skip_download: bool = False,
    skip_asr: bool = False,
    bundle_dir: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Execute ordered pipeline stages across multiple personas; per-persona errors are isolated."""
    for st in stages:
        if st not in BATCH_STAGES:
            raise ValueError(f"Unsupported stage '{st}'. Allowed: {', '.join(BATCH_STAGES)}")

    llm: OpenAICompatClient | None = None
    if "extract" in stages:
        load_dotenv_file(root_dir)
        llm = OpenAICompatClient(base_url=base_url, model=model)

    results: list[dict[str, Any]] = []
    for pid in persona_ids:
        log(f"\n=== [{pid}] ===")
        entry: dict[str, Any] = {"persona_id": pid, "status": "ok", "stages": {}}
        try:
            persona = load_persona_config(pid, root_dir)
            data_dir = resolve_data_dir(root_dir, persona.persona_id)

            for stage in stages:
                if stage == "ingest-media":
                    manifest_file = root_dir / "personas" / pid / "media_sources.yaml"
                    if not manifest_file.exists():
                        log(f"  [skip] ingest-media: no {manifest_file.name}")
                        entry["stages"][stage] = {"skipped": True, "reason": "no media_sources.yaml"}
                        continue
                    entry["stages"][stage] = run_media_ingest(
                        root_dir=root_dir,
                        data_dir=data_dir,
                        persona_id=persona.persona_id,
                        display_name=persona.display_name,
                        aliases=persona.aliases,
                        manifest_path=manifest_file,
                        runtime=runtime,
                        media_python=media_python,
                        wsl_python=wsl_python,
                        force=force,
                        skip_download=skip_download,
                        skip_asr=skip_asr,
                        log=log,
                    )
                elif stage == "fetch":
                    count = fetch_corpus(root_dir, data_dir, persona, sources=set(), log=log)
                    entry["stages"][stage] = {"records": count}
                elif stage == "clean":
                    out_file, stats = clean_corpus(data_dir, persona)
                    entry["stages"][stage] = {"output": str(out_file), "stats": stats}
                elif stage == "split":
                    summary, errors = split_corpus(data_dir, persona)
                    if errors:
                        raise RuntimeError("Leakage detected: " + "; ".join(errors))
                    entry["stages"][stage] = summary
                elif stage == "extract":
                    assert llm is not None
                    entry["stages"][stage] = run_extract_pipeline(
                        data_dir,
                        persona,
                        llm,
                        stage="all",
                        max_docs=max_docs,
                        max_chunks=max_chunks,
                    )
                elif stage == "export":
                    entry["stages"][stage] = run_export_pipeline(data_dir, persona)
        except Exception as err:
            entry["status"] = "error"
            entry["error"] = str(err)
            log(f"  [error] {pid}: {err}")
        results.append(entry)

    bundle_report = None
    if bundle_dir is not None:
        ok_ids = [r["persona_id"] for r in results if r["status"] == "ok"]
        bundle_report = bundle_for_dsh(root_dir, ok_ids, bundle_dir)

    return {
        "results": results,
        "bundle": bundle_report,
    }
