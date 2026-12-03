"""Zero-token multimodal media ingestion for bde-persona-forge.

Turns audio/video links, local recordings, or existing subtitles/transcripts into
speaker-isolated JSONL (`context` = host/patient prompt, `text` = target speaker verbatim)
under `data/<persona>/00-local-sources/media.jsonl`, ready for `fetch -> clean -> split`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_WSL_PYTHON = os.environ.get("BDE_FORGE_WSL_PYTHON", "python3")

_SRT_TIME_RE = re.compile(
    r"^\s*(\d{1,2}:)?\d{1,2}:\d{2}[,.]\d{1,3}\s*-->\s*(\d{1,2}:)?\d{1,2}:\d{2}[,.]\d{1,3}"
)
_SPEAKER_LINE_RE = re.compile(
    r"^\s*(?:【\s*)?(?P<speaker>[^：:\n【】]{1,24})(?:\s*】)?\s*[:：]\s*(?P<text>.+?)\s*$"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_FILLER_ONLY_RE = re.compile(
    r"^(?:嗯+|啊+|哦+|喔+|呃+|哎+|对+的?|是+的?|好+的?|行+|可以|没问题|谢谢|感谢|明白|了解|哈哈+|呵呵+|"
    r"没错|确实|真的吗|然后呢|欢迎收听|欢迎来到|点赞关注|一键三连|关注我|记得点赞|下期再见|"
    r"[，,。\.！!？\?、\s~～…]+)+$",
    re.IGNORECASE,
)
_OUTRO_NOISE_RE = re.compile(
    r"(?:一键三连|点个关注|关注不迷路|记得点赞收藏|欢迎在评论区留言|我们下期再见|感谢收听本期节目)",
    re.IGNORECASE,
)


class MediaItem(BaseModel):
    id: str
    url: str | None = None
    local_path: str | None = None
    transcript_path: str | None = None
    event_date: str | None = None
    title: str = ""
    kind: Literal["interview", "consultation", "monologue"] = "interview"
    target_speaker: str | None = None
    enabled: bool = True


class MediaManifest(BaseModel):
    voice_ref: str | None = None
    min_chars: int = 20
    max_turn_chars: int = 1200
    max_context_chars: int = 420
    speaker_similarity_threshold: float = 0.45
    items: list[MediaItem] = Field(default_factory=list)


class TranscriptSegment(BaseModel):
    speaker: str = "0"
    text: str
    start: float | None = None
    end: float | None = None


def windows_to_wsl_path(path: Path) -> str:
    """Convert a Windows path like C:\\foo\\bar into /mnt/c/foo/bar."""
    resolved = str(path.resolve())
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", resolved)
    if not m:
        return resolved.replace("\\", "/")
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def load_media_manifest(persona_id: str, root_dir: Path, manifest_path: Path | None = None) -> MediaManifest:
    """Load `personas/<persona_id>/media_sources.yaml` (or an explicit manifest path)."""
    path = manifest_path or (root_dir / "personas" / persona_id / "media_sources.yaml")
    if not path.exists():
        raise FileNotFoundError(
            f"Media manifest not found: {path}. "
            f"Create personas/{persona_id}/media_sources.yaml first."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return MediaManifest.model_validate(raw)


def _effective_length(text: str) -> int:
    cjk = len(_CJK_RE.findall(text))
    if cjk >= 4:
        return cjk
    return len(re.findall(r"[A-Za-z0-9']+", text))


def is_low_value_utterance(text: str, *, min_chars: int = 20, has_context: bool = False) -> bool:
    """Filter filler acknowledgements and outro boilerplate while preserving terse direct replies."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return True
    if _FILLER_ONLY_RE.match(cleaned):
        return True
    eff = _effective_length(cleaned)
    threshold = max(8, min_chars // 2) if has_context else min_chars
    if eff < threshold:
        return True
    if _OUTRO_NOISE_RE.search(cleaned) and eff < min_chars * 2:
        return True
    return False


def parse_srt_or_vtt(raw_text: str, *, default_speaker: str = "0") -> list[TranscriptSegment]:
    """Parse .srt or .vtt subtitles into TranscriptSegments (preserving speaker prefixes if present)."""
    lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    segments: list[TranscriptSegment] = []
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        text = " ".join(s.strip() for s in buf if s.strip()).strip()
        buf.clear()
        if not text:
            return
        text = re.sub(r"<[^>]+>", "", text).strip()
        if not text:
            return
        m = _SPEAKER_LINE_RE.match(text)
        if m:
            segments.append(TranscriptSegment(speaker=m.group("speaker").strip(), text=m.group("text").strip()))
        else:
            segments.append(TranscriptSegment(speaker=default_speaker, text=text))

    for line in lines:
        s = line.strip()
        if not s or s.upper().startswith("WEBVTT") or s.startswith("Kind:") or s.startswith("Language:"):
            flush()
            continue
        if s.isdigit() and not buf:
            continue
        if _SRT_TIME_RE.match(s):
            flush()
            continue
        buf.append(s)
    flush()
    return segments


def parse_plain_dialogue(raw_text: str, *, default_speaker: str = "0") -> list[TranscriptSegment]:
    """Parse plain text or Markdown interview transcripts (`Speaker: text` lines or paragraphs)."""
    segments: list[TranscriptSegment] = []
    for raw_line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("---"):
            continue
        m = _SPEAKER_LINE_RE.match(line)
        if m:
            segments.append(TranscriptSegment(speaker=m.group("speaker").strip(), text=m.group("text").strip()))
        else:
            segments.append(TranscriptSegment(speaker=default_speaker, text=line))
    return segments


def load_transcript_file(path: Path) -> tuple[list[TranscriptSegment], dict[str, float], dict[str, Any]]:
    """Load transcript segments + optional CAM++ speaker_scores + metadata from .json/.srt/.vtt/.txt/.md."""
    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".json":
        data = json.loads(raw)
        raw_segs = data.get("segments") if isinstance(data, dict) else data
        segments = [
            TranscriptSegment(
                speaker=str(s.get("speaker", "0")),
                text=str(s.get("text", "")).strip(),
                start=s.get("start"),
                end=s.get("end"),
            )
            for s in (raw_segs or [])
            if isinstance(s, dict) and str(s.get("text", "")).strip()
        ]
        scores = (
            {
                str(k): float(v)
                for k, v in (data.get("speaker_scores") or {}).items()
                if isinstance(v, (int, float))
            }
            if isinstance(data, dict)
            else {}
        )
        meta = data.get("meta") if isinstance(data, dict) and isinstance(data.get("meta"), dict) else {}
        return segments, scores, meta
    if suffix in {".srt", ".vtt"}:
        return parse_srt_or_vtt(raw), {}, {}
    return parse_plain_dialogue(raw), {}, {}


def _merge_consecutive_turns(
    segments: list[TranscriptSegment],
    *,
    max_turn_chars: int = 1200,
) -> list[TranscriptSegment]:
    merged: list[TranscriptSegment] = []
    for seg in segments:
        txt = re.sub(r"\s+", " ", seg.text).strip()
        if not txt:
            continue
        if merged and merged[-1].speaker == seg.speaker:
            sep = "" if (_CJK_RE.search(merged[-1].text[-1:]) and _CJK_RE.search(txt[:1])) else " "
            candidate = f"{merged[-1].text}{sep}{txt}"
            if len(candidate) <= max_turn_chars:
                merged[-1] = TranscriptSegment(
                    speaker=merged[-1].speaker,
                    text=candidate,
                    start=merged[-1].start,
                    end=seg.end if seg.end is not None else merged[-1].end,
                )
                continue
        merged.append(TranscriptSegment(speaker=seg.speaker, text=txt, start=seg.start, end=seg.end))
    return merged


def resolve_target_speaker(
    turns: list[TranscriptSegment],
    *,
    kind: str = "interview",
    explicit_speaker: str | None = None,
    target_names: list[str] | None = None,
    speaker_scores: dict[str, float] | None = None,
    similarity_threshold: float = 0.45,
) -> tuple[str | None, str]:
    """Identify which speaker label belongs to the target doctor with ZERO LLM tokens."""
    speakers = list(dict.fromkeys(t.speaker for t in turns if t.text.strip()))
    if not speakers:
        return None, "empty"

    if explicit_speaker and explicit_speaker in speakers:
        return explicit_speaker, "explicit"

    if kind == "monologue" or len(speakers) == 1:
        return speakers[0], "monologue"

    names = [n.strip().lower() for n in (target_names or []) if n and n.strip()]
    if names:
        for sp in speakers:
            sp_low = sp.strip().lower()
            if any(sp_low == name or name in sp_low or sp_low in name for name in names if len(name) >= 2):
                return sp, "name-match"

    if speaker_scores:
        ranked = sorted(
            ((sp, score) for sp, score in speaker_scores.items() if sp in speakers),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if ranked and ranked[0][1] >= similarity_threshold:
            return ranked[0][0], f"voiceprint({ranked[0][1]:.3f})"
        if ranked:
            return None, f"voiceprint-below-threshold(best={ranked[0][1]:.3f})"

    # Zero-token fallback for 2+-speaker interviews without voiceprint:
    # the guest doctor typically talks longer overall and answers after '?' prompts.
    char_totals: dict[str, int] = {sp: 0 for sp in speakers}
    answers_after_q: dict[str, int] = {sp: 0 for sp in speakers}
    for idx, turn in enumerate(turns):
        char_totals[turn.speaker] += len(turn.text)
        if idx > 0 and turns[idx - 1].speaker != turn.speaker:
            prev = turns[idx - 1].text
            if "?" in prev or "？" in prev:
                answers_after_q[turn.speaker] += 1

    best = max(
        speakers,
        key=lambda sp: char_totals[sp] + answers_after_q[sp] * 120,
    )
    return best, "heuristic"


def build_jsonl_records_from_segments(
    *,
    item: MediaItem,
    segments: list[TranscriptSegment],
    manifest: MediaManifest,
    target_names: list[str] | None = None,
    speaker_scores: dict[str, float] | None = None,
    meta: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build speaker-isolated `{id, event_group, event_date, title, content_kind, context, text}` records."""
    turn_cap = min(manifest.max_turn_chars, 420) if item.kind == "monologue" else manifest.max_turn_chars
    turns = _merge_consecutive_turns(segments, max_turn_chars=turn_cap)
    target_sp, method = resolve_target_speaker(
        turns,
        kind=item.kind,
        explicit_speaker=item.target_speaker,
        target_names=target_names,
        speaker_scores=speaker_scores,
        similarity_threshold=manifest.speaker_similarity_threshold,
    )
    resolved_date = item.event_date or (meta or {}).get("event_date")
    resolved_title = item.title or (meta or {}).get("title") or item.id
    content_kind = "document" if item.kind == "monologue" else "interview"

    if target_sp is None:
        return [], {
            "item_id": item.id,
            "target_speaker": None,
            "resolution": method,
            "turns_total": len(turns),
            "records_kept": 0,
            "records_dropped_low_value": 0,
        }

    records: list[dict[str, Any]] = []
    dropped_low = 0
    pending_context: list[str] = []

    for turn in turns:
        if turn.speaker != target_sp:
            pending_context.append(turn.text)
            continue

        ctx_raw = " ".join(pending_context).strip()
        pending_context.clear()
        if len(ctx_raw) > manifest.max_context_chars:
            ctx_raw = ctx_raw[-manifest.max_context_chars :].lstrip()

        if is_low_value_utterance(turn.text, min_chars=manifest.min_chars, has_context=bool(ctx_raw)):
            dropped_low += 1
            continue

        idx = len(records) + 1
        # Keep per-turn title unique so clean.py's title deduplicator never drops later turns
        # from the same interview, while event_group stays identical for leakage-free splitting.
        rec: dict[str, Any] = {
            "id": f"{item.id}-t{idx:03d}",
            "event_group": f"media:{item.id}",
            "title": f"{resolved_title} #{idx:03d}",
            "content_kind": content_kind,
            "text": turn.text,
            "source_kind": item.kind,
        }
        if resolved_date:
            rec["event_date"] = str(resolved_date)
        if ctx_raw:
            rec["context"] = ctx_raw
        records.append(rec)

    stats = {
        "item_id": item.id,
        "target_speaker": target_sp,
        "resolution": method,
        "turns_total": len(turns),
        "records_kept": len(records),
        "records_dropped_low_value": dropped_low,
    }
    return records, stats


def _resolve_optional_path(raw: str | None, root_dir: Path) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (root_dir / p).resolve()


def resolve_asr_runtime(runtime: str = "auto") -> Literal["local", "wsl"]:
    """Resolve whether media ASR runs in the local Python env or via WSL."""
    mode = str(runtime or "auto").strip().lower()
    if mode == "local":
        return "local"
    if mode == "wsl":
        return "wsl"
    if importlib.util.find_spec("funasr") is not None:
        return "local"
    if os.name == "nt" and shutil.which("wsl.exe"):
        return "wsl"
    return "local"


def invoke_wsl_asr_worker(
    *,
    job_file: Path,
    wsl_python: str = DEFAULT_WSL_PYTHON,
    force: bool = False,
    skip_download: bool = False,
    log: Callable[[str], None] = print,
) -> None:
    """Invoke `wsl_asr_worker.py` inside WSL with GPU FunASR + CAM++."""
    worker_win = Path(__file__).resolve().with_name("wsl_asr_worker.py")
    worker_wsl = windows_to_wsl_path(worker_win)
    job_wsl = windows_to_wsl_path(job_file)
    flags = ""
    if force:
        flags += " --force"
    if skip_download:
        flags += " --skip-download"
    bash_cmd = f'{wsl_python} "{worker_wsl}" --job "{job_wsl}"{flags}'
    log(f"[wsl-asr] running: {bash_cmd}")
    proc = subprocess.run(
        ["wsl.exe", "bash", "-lc", bash_cmd],
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"WSL ASR worker failed with exit code {proc.returncode}")


def invoke_asr_worker(
    *,
    job_file: Path,
    runtime: str = "auto",
    media_python: str | None = None,
    wsl_python: str = DEFAULT_WSL_PYTHON,
    force: bool = False,
    skip_download: bool = False,
    log: Callable[[str], None] = print,
) -> None:
    """Invoke the standalone ASR + CAM++ worker in either local Python or WSL."""
    resolved = resolve_asr_runtime(runtime)
    if resolved == "wsl":
        invoke_wsl_asr_worker(
            job_file=job_file,
            wsl_python=wsl_python,
            force=force,
            skip_download=skip_download,
            log=log,
        )
        return

    worker_path = Path(__file__).resolve().with_name("wsl_asr_worker.py")
    py_exe = media_python or os.environ.get("BDE_FORGE_MEDIA_PYTHON") or sys.executable
    cmd = [py_exe, str(worker_path), "--job", str(job_file)]
    if force:
        cmd.append("--force")
    if skip_download:
        cmd.append("--skip-download")
    log(f"[local-asr] running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Local ASR worker failed with exit code {proc.returncode}")


def run_media_ingest(
    *,
    root_dir: Path,
    data_dir: Path,
    persona_id: str,
    display_name: str,
    aliases: list[str] | None = None,
    manifest_path: Path | None = None,
    runtime: str = "auto",
    media_python: str | None = None,
    wsl_python: str = DEFAULT_WSL_PYTHON,
    force: bool = False,
    skip_download: bool = False,
    skip_asr: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run zero-token media ingestion and write `00-local-sources/media.jsonl`."""
    manifest = load_media_manifest(persona_id, root_dir, manifest_path=manifest_path)
    media_dir = data_dir / "00-media"
    audio_dir = media_dir / "audio"
    transcripts_dir = media_dir / "transcripts"
    local_sources_dir = data_dir / "00-local-sources"
    for d in (media_dir, audio_dir, transcripts_dir, local_sources_dir):
        d.mkdir(parents=True, exist_ok=True)

    enabled_items = [item for item in manifest.items if item.enabled]
    if not enabled_items:
        log(f"[ingest-media] {persona_id}: no enabled items in manifest")
        return {"persona_id": persona_id, "items": [], "total_records": 0, "output_file": None}

    resolved_runtime = resolve_asr_runtime(runtime)
    path_fmt = windows_to_wsl_path if resolved_runtime == "wsl" else (lambda p: str(p.resolve()))

    asr_tasks: list[dict[str, Any]] = []
    voice_ref_path = _resolve_optional_path(manifest.voice_ref, root_dir)
    for item in enabled_items:
        explicit_tr = _resolve_optional_path(item.transcript_path, root_dir)
        cached_tr = transcripts_dir / f"{item.id}.json"
        if explicit_tr and explicit_tr.exists():
            continue
        if cached_tr.exists() and not force:
            continue
        local_audio = _resolve_optional_path(item.local_path, root_dir)
        if item.url or (local_audio and local_audio.exists()):
            asr_tasks.append(
                {
                    "id": item.id,
                    "url": item.url,
                    "local_path": path_fmt(local_audio) if local_audio else None,
                    "kind": item.kind,
                    "event_date": item.event_date,
                    "title": item.title,
                    "output_json": path_fmt(cached_tr),
                }
            )

    if asr_tasks and not skip_asr:
        job_file = media_dir / "asr_job.json"
        job_payload = {
            "persona_id": persona_id,
            "audio_dir": path_fmt(audio_dir),
            "voice_ref": path_fmt(voice_ref_path) if (voice_ref_path and voice_ref_path.exists()) else None,
            "tasks": asr_tasks,
        }
        job_file.write_text(json.dumps(job_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        invoke_asr_worker(
            job_file=job_file,
            runtime=resolved_runtime,
            media_python=media_python,
            wsl_python=wsl_python,
            force=force,
            skip_download=skip_download,
            log=log,
        )

    target_names = [display_name, *(aliases or [])]
    all_records: list[dict[str, Any]] = []
    item_reports: list[dict[str, Any]] = []

    for item in enabled_items:
        tr_path = _resolve_optional_path(item.transcript_path, root_dir)
        if not (tr_path and tr_path.exists()):
            tr_path = transcripts_dir / f"{item.id}.json"
        if not tr_path.exists():
            item_reports.append({"item_id": item.id, "status": "missing_transcript", "records_kept": 0})
            log(f"  [skip] {item.id}: transcript not found at {tr_path}")
            continue

        segments, speaker_scores, meta = load_transcript_file(tr_path)
        recs, stats = build_jsonl_records_from_segments(
            item=item,
            segments=segments,
            manifest=manifest,
            target_names=target_names,
            speaker_scores=speaker_scores,
            meta=meta,
        )
        all_records.extend(recs)
        item_reports.append({"status": "ok", **stats})
        log(
            f"  [ok] {item.id}: speaker={stats['target_speaker']} ({stats['resolution']}), "
            f"kept={stats['records_kept']}, dropped={stats['records_dropped_low_value']}"
        )

    out_file = local_sources_dir / "media.jsonl"
    with out_file.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "persona_id": persona_id,
        "items": item_reports,
        "total_records": len(all_records),
        "output_file": str(out_file),
    }
