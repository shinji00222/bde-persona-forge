"""Standalone GPU/CPU worker for zero-token audio download, FunASR diarization, and CAM++ voiceprint matching.

Runs in its own environment (either locally via `pip install -e ".[media]"` or inside a separate WSL GPU venv)
with zero imports from `bde_persona_forge`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _ensure_venv_bin_on_path() -> None:
    # Do NOT resolve sys.executable, which is often a symlink to /usr/bin/python3.
    venv_bin = str(Path(sys.executable).parent)
    if venv_bin and venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
        current = os.environ.get("PATH", "")
        os.environ["PATH"] = f"{venv_bin}{os.pathsep}{current}" if current else venv_bin


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _require_tools(need_download: bool) -> None:
    _ensure_venv_bin_on_path()
    missing_sys: list[str] = []
    if not _find_ffmpeg():
        missing_sys.append("ffmpeg")
    if need_download and not shutil.which("yt-dlp"):
        # Also allow `python -m yt_dlp` inside the venv.
        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            missing_sys.append("yt-dlp")
    missing_py: list[str] = []
    for pkg in ("funasr", "soundfile", "numpy"):
        try:
            __import__(pkg)
        except ImportError:
            missing_py.append(pkg)
    if missing_sys or missing_py:
        hints = []
        if missing_sys:
            hints.append(f"system packages: {', '.join(missing_sys)}")
        if missing_py:
            hints.append(f"python packages: {', '.join(missing_py)}")
        raise RuntimeError(
            "Missing optional media dependencies (" + "; ".join(hints) + "). "
            "Install `ffmpeg` on the system and `pip install -e \".[media]\"` in the target Python environment."
        )


def _download_audio(url: str, audio_dir: Path, item_id: str) -> tuple[Path, dict[str, Any]]:
    """Download best audio via yt-dlp without touching video streams."""
    out_tpl = str(audio_dir / f"{item_id}.%(ext)s")
    cmd = [
        "yt-dlp" if shutil.which("yt-dlp") else "python",
        *([] if shutil.which("yt-dlp") else ["-m", "yt_dlp"]),
        "--no-playlist",
        "-x",
        "--audio-format",
        "wav",
        "--write-info-json",
        "-o",
        out_tpl,
        url,
    ]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp failed for {item_id} ({url}) with exit code {proc.returncode}")

    wav_path = audio_dir / f"{item_id}.wav"
    if not wav_path.exists():
        matches = sorted(audio_dir.glob(f"{item_id}.*"))
        audio_matches = [m for m in matches if m.suffix.lower() not in {".json", ".part", ".ytdl"}]
        if not audio_matches:
            raise FileNotFoundError(f"Downloaded audio not found for {item_id} in {audio_dir}")
        wav_path = audio_matches[0]

    meta: dict[str, Any] = {}
    info_json = audio_dir / f"{item_id}.info.json"
    if info_json.exists():
        try:
            info = json.loads(info_json.read_text(encoding="utf-8", errors="ignore"))
            raw_date = str(info.get("upload_date") or "").strip()
            if len(raw_date) == 8 and raw_date.isdigit():
                meta["event_date"] = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
            if info.get("title"):
                meta["title"] = str(info["title"]).strip()
        except Exception:
            pass
    return wav_path, meta


def _to_mono_16k_wav(src: Path, dst: Path) -> Path:
    ffmpeg_exe = _find_ffmpeg() or "ffmpeg"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(dst),
    ]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(f"ffmpeg failed to decode {src}")
    return dst


def _extract_segments(asr_result: Any) -> list[dict[str, Any]]:
    if not asr_result:
        return []
    first = asr_result[0] if isinstance(asr_result, list) else asr_result
    if not isinstance(first, dict):
        return []
    sent_info = first.get("sentence_info")
    if isinstance(sent_info, list) and sent_info:
        segments: list[dict[str, Any]] = []
        for s in sent_info:
            if not isinstance(s, dict):
                continue
            txt = str(s.get("text") or "").strip()
            if not txt:
                continue
            sp = s.get("spk")
            segments.append(
                {
                    "speaker": str(sp if sp is not None else "0"),
                    "text": txt,
                    "start": float(s["start"]) / 1000.0 if isinstance(s.get("start"), (int, float)) else None,
                    "end": float(s["end"]) / 1000.0 if isinstance(s.get("end"), (int, float)) else None,
                }
            )
        return segments
    text = str(first.get("text") or "").strip()
    return [{"speaker": "0", "text": text, "start": None, "end": None}] if text else []


def _cosine(a: Any, b: Any) -> float:
    import numpy as np

    va = np.asarray(a, dtype="float32").reshape(-1)
    vb = np.asarray(b, dtype="float32").reshape(-1)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _score_speakers_against_voice_ref(
    sv_model: Any,
    wav_16k: Path,
    voice_ref_16k: Path,
    segments: list[dict[str, Any]],
) -> dict[str, float]:
    """Compare each detected speaker's audio slice against `voice_ref` using CAM++ embeddings."""
    import numpy as np
    import soundfile as sf

    ref_res = sv_model.generate(input=str(voice_ref_16k))
    ref_emb = ref_res[0].get("spk_embedding") if ref_res else None
    if ref_emb is None:
        return {}

    audio_data, sr = sf.read(str(wav_16k), dtype="float32")
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)

    by_speaker: dict[str, list[Any]] = {}
    for seg in segments:
        start, end = seg.get("start"), seg.get("end")
        if start is None or end is None or end <= start:
            continue
        i0 = max(0, int(start * sr))
        i1 = min(len(audio_data), int(end * sr))
        if i1 - i0 < int(0.4 * sr):
            continue
        sp = str(seg.get("speaker", "0"))
        bucket = by_speaker.setdefault(sp, [])
        total_samples = sum(len(c) for c in bucket)
        if total_samples < 30 * sr:
            bucket.append(audio_data[i0:i1])

    scores: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="campp-spk-") as tmpdir:
        for sp, chunks in by_speaker.items():
            concat = np.concatenate(chunks)[: 30 * sr]
            if len(concat) < int(1.5 * sr):
                continue
            sp_wav = Path(tmpdir) / f"spk-{sp}.wav"
            sf.write(str(sp_wav), concat, sr)
            res = sv_model.generate(input=str(sp_wav))
            emb = res[0].get("spk_embedding") if res else None
            if emb is not None:
                scores[sp] = round(_cosine(ref_emb, emb), 4)
    return scores


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_job(job_path: Path, *, force: bool = False, skip_download: bool = False) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = job.get("tasks") or []
    if not tasks:
        return

    need_download = any(t.get("url") and not t.get("local_path") for t in tasks) and not skip_download
    _require_tools(need_download)

    import torch
    from funasr import AutoModel

    # Work around FunASR + umap-learn>=0.6 TypeError when >2048 speaker segments pass a torch.Tensor.
    try:
        from funasr.models.campplus.cluster_backend import UmapHdbscan

        _orig_umap_call = UmapHdbscan.__call__

        def _numpy_safe_umap_call(self: Any, X: Any) -> Any:
            if hasattr(X, "detach"):
                X = X.detach().cpu().numpy()
            return _orig_umap_call(self, X)

        UmapHdbscan.__call__ = _numpy_safe_umap_call  # type: ignore[method-assign]
    except Exception:
        pass

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[wsl-asr] loading FunASR paraformer-zh + cam++ on {device}...")
    asr_model = AutoModel(
        model="paraformer-zh",
        vad_model="fsmn-vad",
        punc_model="ct-punc",
        spk_model="cam++",
        device=device,
        disable_update=True,
    )

    audio_dir = Path(job["audio_dir"])
    audio_dir.mkdir(parents=True, exist_ok=True)

    sv_model = None
    voice_ref_16k: Path | None = None
    voice_ref_raw = job.get("voice_ref")
    if voice_ref_raw and Path(voice_ref_raw).exists():
        print(f"[wsl-asr] loading CAM++ speaker verification model for voice_ref={voice_ref_raw}...")
        sv_model = AutoModel(
            model="iic/speech_campplus_sv_zh-cn_16k-common",
            device=device,
            disable_update=True,
        )
        voice_ref_16k = audio_dir / "_voice_ref_16k.wav"
        _to_mono_16k_wav(Path(voice_ref_raw), voice_ref_16k)

    for task in tasks:
        item_id = task["id"]
        out_json = Path(task["output_json"])
        if out_json.exists() and not force:
            print(f"[wsl-asr] skip cached {item_id} -> {out_json}")
            continue

        meta: dict[str, Any] = {}
        if task.get("event_date"):
            meta["event_date"] = task["event_date"]
        if task.get("title"):
            meta["title"] = task["title"]

        src_audio: Path | None = Path(task["local_path"]) if task.get("local_path") else None
        cached_wav = audio_dir / f"{item_id}.wav"
        cached_16k = audio_dir / f"{item_id}.16k.wav"
        if (not src_audio or not src_audio.exists()) and cached_wav.exists():
            src_audio = cached_wav
        elif (not src_audio or not src_audio.exists()) and cached_16k.exists():
            src_audio = cached_16k
        elif (not src_audio or not src_audio.exists()) and task.get("url") and not skip_download:
            downloaded, dl_meta = _download_audio(task["url"], audio_dir, item_id)
            src_audio = downloaded
            for k, v in dl_meta.items():
                meta.setdefault(k, v)

        if not src_audio or not src_audio.exists():
            raise FileNotFoundError(f"No audio source available for task '{item_id}'")

        wav_16k = audio_dir / f"{item_id}.16k.wav"
        if src_audio != wav_16k:
            _to_mono_16k_wav(src_audio, wav_16k)

        print(f"[wsl-asr] transcribing {item_id} ({wav_16k.name})...")
        asr_res = asr_model.generate(input=str(wav_16k), batch_size_s=300)
        segments = _extract_segments(asr_res)

        speaker_scores: dict[str, float] = {}
        if sv_model is not None and voice_ref_16k is not None and len({s["speaker"] for s in segments}) > 1:
            speaker_scores = _score_speakers_against_voice_ref(sv_model, wav_16k, voice_ref_16k, segments)

        _atomic_write_json(
            out_json,
            {
                "item_id": item_id,
                "meta": meta,
                "speaker_scores": speaker_scores,
                "segments": segments,
            },
        )
        print(f"[wsl-asr] wrote {len(segments)} segments -> {out_json}")


def main() -> int:
    parser = argparse.ArgumentParser(description="WSL GPU FunASR + CAM++ worker")
    parser.add_argument("--job", required=True, help="Path to asr_job.json")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    run_job(Path(args.job), force=args.force, skip_download=args.skip_download)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
