from __future__ import annotations

import io
import json
import os
import shutil
import threading
import traceback
import webbrowser
from contextlib import redirect_stdout
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..adapters import fetch_source
from ..config import load_persona_config
from ..llm import OpenAICompatClient, load_dotenv_file
from ..pipeline.clean import run_clean_files
from ..pipeline.export import run_export_pipeline
from ..pipeline.extract import run_extract_pipeline
from ..pipeline.split import run_split_file
from ..pipeline.validate import check_split_leakage
from ..schemas import CleanedRecord


class TaskRunner:
    """Single-worker background task runner with live log buffer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running = False
        self.action: str | None = None
        self.status: str = "idle"  # idle | running | done | error
        self.logs: list[str] = []
        self.result: Any = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "action": self.action,
                "status": self.status,
                "logs": list(self.logs[-200:]),
                "result": self.result,
            }

    def append(self, line: str) -> None:
        with self._lock:
            self.logs.append(line)

    def start(self, action: str, fn) -> bool:
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.action = action
            self.status = "running"
            self.logs = [f"[start] {action}"]
            self.result = None

        def _worker() -> None:
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    res = fn(self.append)
                out = buf.getvalue().strip()
                if out:
                    for ln in out.splitlines():
                        self.append(ln)
                with self._lock:
                    self.result = res
                    self.status = "done"
                    self.logs.append(f"[done] {action}")
            except Exception as exc:
                out = buf.getvalue().strip()
                if out:
                    for ln in out.splitlines():
                        self.append(ln)
                self.append(f"[ERROR] {exc}")
                self.append(traceback.format_exc(limit=4))
                with self._lock:
                    self.status = "error"
            finally:
                with self._lock:
                    self.running = False

        threading.Thread(target=_worker, daemon=True).start()
        return True


def _resolve_data_dir(root_dir: Path, persona_id: str) -> Path:
    override = os.environ.get("BDE_FORGE_DATA_DIR")
    base = Path(override).resolve() if override else (root_dir / "data")
    return base / persona_id


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


def _read_jsonl_page(path: Path, *, limit: int = 50, query: str = "") -> list[dict[str, Any]]:
    if not path.exists():
        return []
    q = query.strip().lower()
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if q and q not in ln.lower():
                continue
            items.append(json.loads(ln))
            if len(items) >= limit:
                break
    return items


def _read_env_settings(root_dir: Path) -> dict[str, Any]:
    load_dotenv_file(root_dir)
    env_path = root_dir / ".env"
    file_vals: dict[str, str] = {}
    if env_path.exists():
        for ln in env_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            file_vals[k.strip()] = v.strip().strip('"').strip("'")
    api_key = file_vals.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    return {
        "has_api_key": bool(api_key),
        "api_key_masked": f"{api_key[:5]}...{api_key[-4:]}" if len(api_key) >= 12 else ("***" if api_key else ""),
        "base_url": file_vals.get("LLM_BASE_URL") or os.environ.get("LLM_BASE_URL") or "https://api.deepseek.com/v1",
        "model": file_vals.get("LLM_MODEL") or os.environ.get("LLM_MODEL") or "deepseek-chat",
    }


def _save_env_settings(root_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    env_path = root_dir / ".env"
    existing: dict[str, str] = {}
    if env_path.exists():
        for ln in env_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            existing[k.strip()] = v.strip().strip('"').strip("'")

    new_key = str(payload.get("api_key") or "").strip()
    if new_key:
        existing["DEEPSEEK_API_KEY"] = new_key
        os.environ["DEEPSEEK_API_KEY"] = new_key
    base_url = str(payload.get("base_url") or "").strip()
    if base_url:
        existing["LLM_BASE_URL"] = base_url
        os.environ["LLM_BASE_URL"] = base_url
    model = str(payload.get("model") or "").strip()
    if model:
        existing["LLM_MODEL"] = model
        os.environ["LLM_MODEL"] = model

    lines = [f"{k}={v}" for k, v in existing.items()]
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _read_env_settings(root_dir)


def create_server(root_dir: Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    root_dir = root_dir.resolve()
    index_html = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
    runner = TaskRunner()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                body = index_html.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/personas":
                pdir = root_dir / "personas"
                names = []
                if pdir.exists():
                    for d in sorted(pdir.iterdir()):
                        if d.is_dir() and d.name != "_template" and (d / "persona.yaml").exists():
                            names.append(d.name)
                self._send_json({"personas": names})
                return

            if path == "/api/settings":
                self._send_json(_read_env_settings(root_dir))
                return

            if path == "/api/task":
                self._send_json(runner.snapshot())
                return

            if path == "/api/overview":
                persona_id = (qs.get("persona") or [""])[0]
                if not persona_id:
                    self._send_json({"error": "missing persona"}, 400)
                    return
                data_dir = _resolve_data_dir(root_dir, persona_id)
                raw_dir = data_dir / "01-raw"
                raw_count = sum(_count_jsonl(fp) for fp in raw_dir.glob("*.jsonl")) if raw_dir.exists() else 0
                cleaned_file = data_dir / "02-cleaned" / "cleaned.jsonl"
                micro_file = data_dir / "02-cleaned" / "micro_reactions.jsonl"
                micro_summary_file = data_dir / "02-cleaned" / "micro_reactions.summary.json"
                split_summary_file = data_dir / "03-splits" / "split.summary.json"
                cards_file = data_dir / "04-extracted" / "episodic_memories.jsonl"
                bde_md_file = data_dir / "05-exports" / "system_prompt_bde.md"
                train_eval = data_dir / "04-extracted" / "train.jsonl"
                holdout_eval = data_dir / "04-extracted" / "holdout.jsonl"

                self._send_json(
                    {
                        "persona_id": persona_id,
                        "counts": {
                            "raw": raw_count,
                            "cleaned": _count_jsonl(cleaned_file),
                            "micro_reactions": _count_jsonl(micro_file),
                            "memory_cards": _count_jsonl(cards_file),
                            "train_eval": _count_jsonl(train_eval),
                            "holdout_eval": _count_jsonl(holdout_eval),
                        },
                        "has_bde_prompt": bde_md_file.exists(),
                        "split_summary": json.loads(split_summary_file.read_text(encoding="utf-8"))
                        if split_summary_file.exists()
                        else None,
                        "micro_summary": json.loads(micro_summary_file.read_text(encoding="utf-8"))
                        if micro_summary_file.exists()
                        else None,
                    }
                )
                return

            if path == "/api/persona-yaml":
                persona_id = (qs.get("persona") or [""])[0]
                cfg_path = root_dir / "personas" / persona_id / "persona.yaml"
                if not cfg_path.exists():
                    self._send_json({"error": "not found"}, 404)
                    return
                self._send_json({"yaml": cfg_path.read_text(encoding="utf-8")})
                return

            if path == "/api/records":
                persona_id = (qs.get("persona") or [""])[0]
                kind = (qs.get("kind") or ["cleaned"])[0]
                query = (qs.get("q") or [""])[0]
                limit = min(int((qs.get("limit") or ["40"])[0]), 200)
                data_dir = _resolve_data_dir(root_dir, persona_id)
                mapping = {
                    "cleaned": data_dir / "02-cleaned" / "cleaned.jsonl",
                    "micro": data_dir / "02-cleaned" / "micro_reactions.jsonl",
                    "memory_pool": data_dir / "03-splits" / "memory_pool.jsonl",
                    "train_pool": data_dir / "03-splits" / "train_pool.jsonl",
                    "holdout_pool": data_dir / "03-splits" / "holdout_pool.jsonl",
                    "cards": data_dir / "04-extracted" / "episodic_memories.jsonl",
                    "train_eval": data_dir / "04-extracted" / "train.jsonl",
                    "holdout_eval": data_dir / "04-extracted" / "holdout.jsonl",
                }
                target = mapping.get(kind)
                if not target:
                    self._send_json({"error": f"unknown kind: {kind}"}, 400)
                    return
                self._send_json({"items": _read_jsonl_page(target, limit=limit, query=query)})
                return

            if path == "/api/bde-prompt":
                persona_id = (qs.get("persona") or [""])[0]
                data_dir = _resolve_data_dir(root_dir, persona_id)
                p = data_dir / "05-exports" / "system_prompt_bde.md"
                if not p.exists():
                    self._send_json({"exists": False, "content": ""})
                    return
                self._send_json({"exists": True, "content": p.read_text(encoding="utf-8")})
                return

            self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"invalid JSON: {exc}"}, 400)
                return

            if path == "/api/settings":
                self._send_json(_save_env_settings(root_dir, body))
                return

            if path == "/api/personas/create":
                pid = str(body.get("persona_id") or "").strip().lower()
                if not pid or not all(c.isalnum() or c in "-_" for c in pid) or pid == "_template":
                    self._send_json({"error": "Invalid persona_id (use lowercase letters, digits, - or _)."}, 400)
                    return
                dest = root_dir / "personas" / pid
                if dest.exists():
                    self._send_json({"error": f"Persona '{pid}' already exists."}, 409)
                    return
                shutil.copytree(root_dir / "personas" / "_template", dest)
                cfg = dest / "persona.yaml"
                txt = cfg.read_text(encoding="utf-8").replace("persona_id: example-person", f"persona_id: {pid}")
                native_lang = str(body.get("native_language") or "").strip().replace('"', "").replace("'", "").replace("\n", "").replace("\r", "")
                if native_lang:
                    txt = txt.replace('native_language: "en"', f'native_language: "{native_lang}"', 1)
                cfg.write_text(txt, encoding="utf-8")
                self._send_json({"created": pid})
                return

            if path == "/api/persona-yaml":
                pid = str(body.get("persona") or "").strip()
                content = str(body.get("yaml") or "")
                cfg_path = root_dir / "personas" / pid / "persona.yaml"
                if not cfg_path.parent.exists():
                    self._send_json({"error": "persona not found"}, 404)
                    return
                cfg_path.write_text(content, encoding="utf-8")
                try:
                    load_persona_config(pid, root_dir)
                except Exception as exc:
                    self._send_json({"error": f"Saved, but YAML validation failed: {exc}"}, 400)
                    return
                self._send_json({"saved": True})
                return

            if path == "/api/run":
                action = str(body.get("action") or "")
                pid = str(body.get("persona") or "")
                if not pid:
                    self._send_json({"error": "missing persona"}, 400)
                    return

                def _make_job():
                    if action == "fetch":
                        def _job(log):
                            persona = load_persona_config(pid, root_dir)
                            raw_dir = _resolve_data_dir(root_dir, pid) / "01-raw"
                            raw_dir.mkdir(parents=True, exist_ok=True)
                            selected = set(body.get("sources") or []) or None
                            total = 0
                            for src in persona.sources:
                                if not src.enabled or (selected and src.id not in selected):
                                    continue
                                out = raw_dir / f"{src.id}.jsonl"
                                log(f"[fetch] {src.id} ({src.type}) ...")
                                cnt = 0
                                with out.open("w", encoding="utf-8") as f:
                                    for rec in fetch_source(persona, src, root_dir):
                                        f.write(rec.model_dump_json() + "\n")
                                        cnt += 1
                                log(f"  saved {cnt} records -> {out.name}")
                                total += cnt
                            return {"total_raw": total}
                        return _job

                    if action == "clean":
                        def _job(log):
                            persona = load_persona_config(pid, root_dir)
                            dd = _resolve_data_dir(root_dir, pid)
                            stats = run_clean_files(dd / "01-raw", dd / "02-cleaned" / "cleaned.jsonl", persona.cleaning)
                            log(json.dumps(stats, ensure_ascii=False))
                            return stats
                        return _job

                    if action == "split":
                        def _job(log):
                            persona = load_persona_config(pid, root_dir)
                            dd = _resolve_data_dir(root_dir, pid)
                            splits_dir = dd / "03-splits"
                            summary = run_split_file(dd / "02-cleaned" / "cleaned.jsonl", splits_dir, persona.splitting)

                            def _load(name: str):
                                p = splits_dir / f"{name}.jsonl"
                                return [CleanedRecord.model_validate_json(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

                            errs = check_split_leakage(_load("memory_pool"), _load("train_pool"), _load("holdout_pool"))
                            if errs:
                                raise RuntimeError("Leakage check failed: " + "; ".join(errs))
                            log("Leakage check PASSED: " + json.dumps(summary, ensure_ascii=False))
                            return summary
                        return _job

                    if action == "extract":
                        def _job(log):
                            load_dotenv_file(root_dir)
                            persona = load_persona_config(pid, root_dir)
                            dd = _resolve_data_dir(root_dir, pid)
                            llm = OpenAICompatClient()
                            stage = str(body.get("stage") or "all")
                            max_docs = body.get("max_docs")
                            max_chunks = body.get("max_chunks")
                            log(f"[extract] model={llm.model}, stage={stage}, max_docs={max_docs}, max_chunks={max_chunks}")
                            report = run_extract_pipeline(
                                dd,
                                persona,
                                llm,
                                stage=stage,  # type: ignore[arg-type]
                                max_docs=int(max_docs) if max_docs not in (None, "") else None,
                                max_chunks=int(max_chunks) if max_chunks not in (None, "") else None,
                            )
                            log(json.dumps(report, ensure_ascii=False))
                            return report
                        return _job

                    if action == "export":
                        def _job(log):
                            persona = load_persona_config(pid, root_dir)
                            dd = _resolve_data_dir(root_dir, pid)
                            dsh_dir_str = str(body.get("dsh_memories_dir") or "").strip()
                            dsh_dir = Path(dsh_dir_str).resolve() if dsh_dir_str else None
                            summary = run_export_pipeline(dd, persona, dsh_memories_dir=dsh_dir)
                            log(json.dumps(summary, ensure_ascii=False))
                            return summary
                        return _job

                    return None

                job = _make_job()
                if job is None:
                    self._send_json({"error": f"unknown action: {action}"}, 400)
                    return
                ok = runner.start(f"{action}:{pid}", job)
                if not ok:
                    self._send_json({"error": "Another task is currently running."}, 409)
                    return
                self._send_json({"started": True, "action": action})
                return

            self._send_json({"error": "not found"}, 404)

    return ThreadingHTTPServer((host, port), Handler)


def serve_ui(root_dir: Path, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    server = create_server(root_dir, host=host, port=port)
    url = f"http://{host}:{port}"
    print(f"[bde-forge ui] running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[bde-forge ui] stopped.")
    finally:
        server.server_close()
