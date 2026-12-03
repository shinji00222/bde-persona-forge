from __future__ import annotations

import json
from pathlib import Path

from bde_persona_forge.cli import build_parser
from bde_persona_forge.config import load_persona_config
from bde_persona_forge.pipeline.batch import bundle_for_dsh, discover_persona_ids, run_batch_pipeline
from bde_persona_forge.pipeline.media_ingest import (
    MediaItem,
    MediaManifest,
    TranscriptSegment,
    build_jsonl_records_from_segments,
    parse_plain_dialogue,
    parse_srt_or_vtt,
    resolve_asr_runtime,
    resolve_target_speaker,
    run_media_ingest,
    windows_to_wsl_path,
)
from bde_persona_forge.pipeline.workflow import clean_corpus, fetch_corpus, split_corpus


def test_parse_srt_and_plain_dialogue() -> None:
    srt = (
        "1\n"
        "00:00:01,000 --> 00:00:04,500\n"
        "主持人：胸痛怎么分辨是不是心梗？\n\n"
        "2\n"
        "00:00:05,000 --> 00:00:10,000\n"
        "<b>王医生：</b>压榨性胸痛伴冷汗必须立刻查心电图。\n"
    )
    segs = parse_srt_or_vtt(srt)
    assert len(segs) == 2
    assert segs[0].speaker == "主持人"
    assert segs[1].speaker == "王医生"
    assert "<b>" not in segs[1].text

    plain = "# 访谈\n患者：我吃药胃不舒服\n李主任：先别自己停药，明天来复查肝肾功能。\n"
    p_segs = parse_plain_dialogue(plain)
    assert [(s.speaker, s.text) for s in p_segs] == [
        ("患者", "我吃药胃不舒服"),
        ("李主任", "先别自己停药，明天来复查肝肾功能。"),
    ]


def test_resolve_target_speaker_priorities() -> None:
    turns = [
        TranscriptSegment(speaker="0", text="您怎么看待过度检查的问题？"),
        TranscriptSegment(speaker="1", text="我觉得有些基础排查不能省，尤其是高危胸痛患者，必须先做心电图和肌钙蛋白排除致命风险。"),
        TranscriptSegment(speaker="0", text="那如果患者嫌贵呢？"),
        TranscriptSegment(speaker="1", text="嫌贵也得把风险讲透，红线检查不能让步，其他可以缓一缓。"),
    ]
    assert resolve_target_speaker(turns, explicit_speaker="0") == ("0", "explicit")
    assert resolve_target_speaker(turns, kind="monologue") == ("0", "monologue")

    named_turns = [
        TranscriptSegment(speaker="主持人", text="请谈谈您的红线"),
        TranscriptSegment(speaker="陈医生", text="重症医学第一件事是先保住器官灌注，再谈后面。"),
    ]
    assert resolve_target_speaker(named_turns, target_names=["陈医生", "陈主任"]) == ("陈医生", "name-match")

    # Voiceprint match & below-threshold rejection
    sp, method = resolve_target_speaker(turns, speaker_scores={"0": 0.12, "1": 0.78}, similarity_threshold=0.45)
    assert sp == "1"
    assert method.startswith("voiceprint(")

    sp_low, method_low = resolve_target_speaker(turns, speaker_scores={"0": 0.15, "1": 0.22}, similarity_threshold=0.45)
    assert sp_low is None
    assert "below-threshold" in method_low

    # Heuristic fallback without voiceprint or name
    assert resolve_target_speaker(turns) == ("1", "heuristic")


def test_build_jsonl_context_pairing_filler_drop_and_clean_split_no_dup(tmp_path: Path) -> None:
    manifest = MediaManifest(min_chars=12)
    item = MediaItem(
        id="ep01",
        title="急诊室真实病例复盘与红线讨论",
        event_date="2024-05-01",
        kind="interview",
    )
    segments = [
        TranscriptSegment(speaker="0", text="患者半夜胸闷，家属不想来医院，说先观察行不行？"),
        TranscriptSegment(speaker="1", text="嗯嗯。"),  # filler, must drop
        TranscriptSegment(speaker="1", text="绝对不行，"),  # merged with next segment
        TranscriptSegment(speaker="1", text="只要有出冷汗、放射痛，必须立刻打120做心电图，不能在家赌。"),
        TranscriptSegment(speaker="0", text="一键三连关注我们"),
        TranscriptSegment(speaker="0", text="如果心电图第一次正常呢？"),
        TranscriptSegment(speaker="1", text="一次正常不能排除心梗，要间隔复查肌钙蛋白和心电图动态变化。"),
    ]
    records, stats = build_jsonl_records_from_segments(
        item=item,
        segments=segments,
        manifest=manifest,
        speaker_scores={"0": 0.11, "1": 0.73},
    )
    assert stats["records_kept"] == 2
    assert records[0]["context"].startswith("患者半夜胸闷")
    assert "绝对不行" in records[0]["text"]
    assert records[0]["title"] != records[1]["title"]
    assert records[0]["event_group"] == records[1]["event_group"] == "media:ep01"
    assert records[0]["content_kind"] == "interview"


def _setup_mock_persona(root: Path, pid: str, display_name: str, *, with_export: bool = False) -> None:
    p_dir = root / "personas" / pid
    p_dir.mkdir(parents=True, exist_ok=True)
    (p_dir / "persona.yaml").write_text(
        json.dumps(
            {
                "persona_id": pid,
                "display_name": display_name,
                "native_language": "zh",
                "aliases": [display_name],
                "sources": [
                    {
                        "id": "local-media",
                        "type": "local_text",
                        "enabled": True,
                        "path": f"./data/{pid}/00-local-sources",
                    }
                ],
                "cleaning": {
                    "min_words_interview": 10,
                    "min_words_social": 8,
                    "drop_retweets": True,
                    "drop_replies_without_context": True,
                    "strip_urls": True,
                    "dedup_threshold": 0.85,
                    "require_event_date": False,
                },
                "splitting": {
                    "memory_ratio": 0.6,
                    "train_ratio": 0.2,
                    "holdout_ratio": 0.2,
                    "prefer_recent_for_holdout": True,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    tr_dir = root / "data" / pid / "00-media" / "transcripts"
    tr_dir.mkdir(parents=True, exist_ok=True)
    episodes = [
        ("ep01", "2023-01-10", "患者发热三天咳嗽", f"{display_name}：先问清楚有没有基础病和呼吸困难，不能一上来就输抗生素。", "回家多喝温水，若体温持续超过三十九度或气促立刻复诊。"),
        ("ep02", "2023-06-15", "老人反复头晕嫌检查贵", f"{display_name}：头晕伴站立不稳时血压心电图和血常规不能省，先排危重再谈省钱。", "起床动作慢一点，早晚各测一次卧位和立位血压记录下来。"),
        ("ep03", "2024-02-20", "家属要求开昂贵免疫针", f"{display_name}：没有明确适应证绝不乱开，花钱买心理安慰反而增加副作用风险。", "把省下来的钱用在规律饮食和睡眠管理上，比打营养针管用得多。"),
        ("ep04", "2024-08-12", "年轻患者胸痛急诊分诊", f"{display_name}：胸痛先排主动脉夹层、肺栓塞和心梗，哪怕概率低也要兜住底线。", "千万别自己走着去医院，疼痛持续二十分钟以上直接叫救护车。"),
        ("ep05", "2025-01-05", "慢病患者想自行停药", f"{display_name}：血压稳住是药的功劳不是病好了，停药前必须复诊评估。", "哪怕改半片剂量也要带着近两周的血压本子找主治医生调方案。"),
    ]
    items = []
    for eid, dt, ctx, ans, ans2 in episodes:
        t_path = tr_dir / f"{eid}.json"
        t_path.write_text(
            json.dumps(
                {
                    "meta": {"event_date": dt, "title": f"{display_name}访谈{eid}"},
                    "speaker_scores": {"0": 0.1, "1": 0.82},
                    "segments": [
                        {"speaker": "0", "text": ctx},
                        {"speaker": "1", "text": ans},
                        {"speaker": "0", "text": "那平时需要注意什么？"},
                        {"speaker": "1", "text": ans2},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        items.append({"id": eid, "transcript_path": str(t_path), "event_date": dt, "title": f"长访谈记录{eid}", "kind": "interview"})

    import yaml

    (p_dir / "media_sources.yaml").write_text(
        yaml.safe_dump({"items": items}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    if with_export:
        exp = root / "data" / pid / "05-exports"
        (exp / "core").mkdir(parents=True, exist_ok=True)
        (exp / "memories").mkdir(parents=True, exist_ok=True)
        (exp / "core" / "bde.md").write_text(f"# {display_name}\n\n## B\n- 临床医生\n", encoding="utf-8")
        (exp / "persona.json").write_text(json.dumps({"id": pid, "displayName": display_name}), encoding="utf-8")


def test_offline_ingest_fetch_clean_split_and_batch_bundle(tmp_path: Path) -> None:
    _setup_mock_persona(tmp_path, "dr-alpha", "张医生", with_export=True)
    _setup_mock_persona(tmp_path, "dr-beta", "李医生", with_export=True)
    (tmp_path / "personas" / "_template").mkdir(parents=True, exist_ok=True)
    (tmp_path / "personas" / "_template" / "persona.yaml").write_text("persona_id: t\ndisplay_name: t\n", encoding="utf-8")

    discovered = discover_persona_ids(tmp_path, prefix="dr-")
    assert discovered == ["dr-alpha", "dr-beta"]

    # Run zero-token batch ingest -> fetch -> clean -> split -> bundle without touching WSL or LLM APIs.
    out_bundle = tmp_path / "dsh-bundle"
    report = run_batch_pipeline(
        root_dir=tmp_path,
        persona_ids=discovered,
        stages=["ingest-media", "fetch", "clean", "split"],
        skip_asr=True,
        bundle_dir=out_bundle,
    )
    assert all(r["status"] == "ok" for r in report["results"])
    alpha_clean = report["results"][0]["stages"]["clean"]["stats"]
    assert alpha_clean["kept"] == 10  # 5 episodes * 2 turns each, zero false title dedup!
    assert alpha_clean.get("dropped_title_dup", 0) == 0

    split_summary = report["results"][0]["stages"]["split"]
    assert split_summary["memory_pool"] >= 2
    assert split_summary["holdout_pool"] >= 2

    bundle = report["bundle"]
    assert len(bundle["bundled"]) == 2
    assert (out_bundle / "dr-alpha" / "core" / "bde.md").exists()
    assert (out_bundle / "dr-alpha" / "core" / "history").is_dir()
    assert (out_bundle / "dr-alpha" / "memories").is_dir()

    # Check direct single-persona ingest + workflow compatibility
    p = load_persona_config("dr-alpha", tmp_path)
    data_dir = tmp_path / "data" / "dr-alpha"
    res = run_media_ingest(
        root_dir=tmp_path,
        data_dir=data_dir,
        persona_id=p.persona_id,
        display_name=p.display_name,
        aliases=p.aliases,
        skip_asr=True,
    )
    assert res["total_records"] == 10
    assert fetch_corpus(tmp_path, data_dir, p, sources=set(), log=lambda _: None) == 10
    _, stats = clean_corpus(data_dir, p)
    assert stats["kept"] == 10
    _, errs = split_corpus(data_dir, p)
    assert errs == []

    # WSL path helper + runtime resolution + CLI parser smoke
    assert windows_to_wsl_path(Path("C:/Users/test/a.wav")) == "/mnt/c/Users/test/a.wav"
    assert resolve_asr_runtime("local") == "local"
    assert resolve_asr_runtime("wsl") == "wsl"
    parser = build_parser()
    ns = parser.parse_args(["batch-run", "--prefix", "dr-", "--stages", "ingest-media,fetch,clean,split", "--skip-asr"])
    assert ns.command == "batch-run"
    assert ns.prefix == "dr-"
    assert ns.skip_asr is True

    ns_ingest = parser.parse_args(["ingest-media", "--persona", "dr-alpha", "--runtime", "local"])
    assert ns_ingest.command == "ingest-media"
    assert ns_ingest.runtime == "local"

    b_only = bundle_for_dsh(tmp_path, ["dr-alpha", "missing-id"], tmp_path / "b2")
    assert [x["persona_id"] for x in b_only["bundled"]] == ["dr-alpha"]
    assert b_only["skipped"][0]["persona_id"] == "missing-id"


def test_extract_batches_short_interview_turns_without_context_leak() -> None:
    from bde_persona_forge.pipeline.extract import _prepare_work_units
    from bde_persona_forge.schemas import CleanedRecord

    recs = [
        CleanedRecord(
            doc_id=f"d{i}",
            persona_id="dr-alpha",
            source_id="local-media",
            content_kind="interview",
            event_group="local-media:media:ep01",
            event_date="2024-06-01",
            title=f"访谈 #{i}",
            context=f"患者问题{i}：能不能不吃药？",
            text=f"医生回答{i}：高血压停药必须由心内科医生评估。",
            word_count=20,
        )
        for i in range(1, 5)
    ]
    units = _prepare_work_units(recs)
    assert len(units) == 1
    assert "医生回答1" in units[0]["text"] and "医生回答4" in units[0]["text"]
    assert "患者问题1" not in units[0]["text"]
    assert "患者问题1" in units[0]["context_notes"]
