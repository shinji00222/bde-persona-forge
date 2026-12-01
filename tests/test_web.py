from pathlib import Path


def test_web_ui_server_endpoints(tmp_path: Path):
    import threading
    import httpx
    from bde_persona_forge.web.server import create_server

    tpl_dir = tmp_path / "personas" / "_template"
    tpl_dir.mkdir(parents=True)
    (tpl_dir / "persona.yaml").write_text("persona_id: example-person\ndisplay_name: Example\n", encoding="utf-8")

    server = create_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        r_html = httpx.get(f"{base}/")
        assert r_html.status_code == 200
        assert "BDE Persona Forge" in r_html.text
        for path, content_type in [("/styles.css", "text/css"), ("/app.js", "text/javascript")]:
            assert path in r_html.text
            asset = httpx.get(base + path)
            assert asset.status_code == 200
            assert asset.headers["content-type"] == f"{content_type}; charset=utf-8"
            assert asset.content.strip()

        r_create = httpx.post(f"{base}/api/personas/create", json={"persona_id": "test-twin"})
        assert r_create.status_code == 200
        assert r_create.json()["created"] == "test-twin"

        r_list = httpx.get(f"{base}/api/personas")
        assert r_list.json()["personas"] == ["test-twin"]

        r_ov = httpx.get(f"{base}/api/overview", params={"persona": "test-twin"})
        assert r_ov.status_code == 200
        assert r_ov.json()["counts"]["cleaned"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_web_create_persona_persists_native_language(tmp_path: Path):
    import threading
    import httpx
    from bde_persona_forge.config import load_persona_config
    from bde_persona_forge.web.server import create_server

    tpl_dir = tmp_path / "personas" / "_template"
    tpl_dir.mkdir(parents=True)
    (tpl_dir / "persona.yaml").write_text(
        'persona_id: example-person\ndisplay_name: Example\nnative_language: "en"\n',
        encoding="utf-8",
    )

    server = create_server(tmp_path, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        r = httpx.post(
            f"http://127.0.0.1:{port}/api/personas/create",
            json={"persona_id": "zh-user", "native_language": "zh"},
        )
        assert r.status_code == 200
        assert r.json()["created"] == "zh-user"
        loaded = load_persona_config("zh-user", tmp_path)
        assert loaded.native_language == "zh"
    finally:
        server.shutdown()
        server.server_close()


def test_cli_and_web_produce_the_same_corpus(tmp_path: Path, monkeypatch):
    import threading
    import time

    import httpx

    from bde_persona_forge.cli import main
    from bde_persona_forge.web.server import create_server

    recipe = tmp_path / "personas" / "demo" / "persona.yaml"
    recipe.parent.mkdir(parents=True)
    recipe.write_text(
        """persona_id: demo
display_name: Demo
sources:
  - {id: notes, type: local_text, path: notes}
  - {id: extra, type: local_text, path: notes}
  - {id: disabled, type: local_text, path: notes, enabled: false}
cleaning:
  min_words_interview: 1
""",
        encoding="utf-8",
    )
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "sample.txt").write_text("A local fixture for the shared corpus workflow.", encoding="utf-8")

    cli_data = tmp_path / "cli-data"
    web_data = tmp_path / "web-data"
    monkeypatch.setenv("BDE_FORGE_DATA_DIR", str(cli_data))
    for action in ("fetch", "clean", "split"):
        args = ["--root", str(tmp_path), action, "--persona", "demo"]
        if action == "fetch":
            args.extend(["--source", "notes", "--source", "disabled"])
        assert main(args) == 0

    monkeypatch.setenv("BDE_FORGE_DATA_DIR", str(web_data))
    server = create_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_address[1]}") as client:
            for action in ("fetch", "clean", "split"):
                response = client.post(
                    "/api/run", json={"action": action, "persona": "demo", "sources": ["notes", "disabled"]},
                )
                response.raise_for_status()
                deadline = time.monotonic() + 5
                task = client.get("/api/task").json()
                while task["running"] and time.monotonic() < deadline:
                    time.sleep(0.01)
                    task = client.get("/api/task").json()
                assert task["status"] == "done" and not task["running"], task

            overview = client.get("/api/overview", params={"persona": "demo"}).json()
            assert overview["counts"]["raw"] == overview["counts"]["cleaned"] == 1
            assert overview["split_summary"]["memory_pool"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    cli_outputs = {path.relative_to(cli_data): path.read_bytes() for path in cli_data.rglob("*") if path.is_file()}
    web_outputs = {path.relative_to(web_data): path.read_bytes() for path in web_data.rglob("*") if path.is_file()}
    assert cli_outputs == web_outputs
