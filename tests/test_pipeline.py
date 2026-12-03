from pathlib import Path

from bde_persona_forge.config import CleaningConfig, PersonaConfig, SplittingConfig
from bde_persona_forge.pipeline.clean import clean_records, normalize_event_date
from bde_persona_forge.pipeline.export import run_export_pipeline
from bde_persona_forge.pipeline.extract import run_extract_pipeline
from bde_persona_forge.pipeline.split import split_by_event_group
from bde_persona_forge.pipeline.validate import check_split_leakage, verify_verbatim_evidence
from bde_persona_forge.schemas import CleanedRecord, EpisodicMemoryCard, RawRecord


def test_normalize_event_date():
    assert normalize_event_date("2024-11-09T12:34:56Z") == "2024-11-09"
    assert normalize_event_date("Wed Oct 10 20:19:24 +0000 2018") == "2018-10-10"
    assert normalize_event_date("Nov 2023") == "2023-11"
    assert normalize_event_date("2021") == "2021"
    assert normalize_event_date("") is None


def test_clean_filters_noise_and_deduplicates():
    cfg = CleaningConfig(min_words_social=8, min_words_interview=10)
    raw = [
        RawRecord(
            record_id="t1",
            persona_id="demo",
            source_id="tweets",
            source_type="tweets_json",
            content_kind="social",
            event_group="tweets:2024-01",
            event_date="2024-01-05",
            text="RT @someone: This retweet should be dropped immediately by rules.",
            is_retweet=True,
        ),
        RawRecord(
            record_id="t2",
            persona_id="demo",
            source_id="tweets",
            source_type="tweets_json",
            content_kind="social",
            event_group="tweets:2024-01",
            event_date="2024-01-05",
            text="@someone True!",
            is_reply=True,
            has_reply_context=False,
        ),
        RawRecord(
            record_id="t3",
            persona_id="demo",
            source_id="tweets",
            source_type="tweets_json",
            content_kind="social",
            event_group="tweets:2024-01",
            event_date="2024-01-05",
            text="First principles engineering means boiling things down to fundamental physics truths https://t.co/abc",
        ),
        RawRecord(
            record_id="t4",
            persona_id="demo",
            source_id="tweets",
            source_type="tweets_json",
            content_kind="social",
            event_group="tweets:2024-01",
            event_date="2024-01-06",
            text="First principles engineering means boiling things down to fundamental physics truths",
        ),
    ]
    cleaned, micro, stats = clean_records(raw, cfg)
    assert len(cleaned) == 1
    assert len(micro) == 1
    assert micro[0].text == "@someone True!"
    assert stats["dropped_retweet"] == 1
    assert stats["routed_micro_reaction"] == 1
    assert stats["dropped_exact_dup"] == 1
    assert "https://" not in cleaned[0].text


def test_leakage_free_split_and_verbatim_gate():
    cfg = CleaningConfig(min_words_interview=5)
    raw = [
        RawRecord(
            record_id=f"ep{i}-seg{j}",
            persona_id="demo",
            source_id="pod",
            source_type="hf_podcast",
            content_kind="interview",
            event_group=f"pod:ep{i}",
            event_date=f"202{i}-05-01",
            text=f"Unique discussion segment {j} from episode {i} about physics and rockets and manufacturing scale.",
        )
        for i in range(1, 5)
        for j in range(2)
    ]
    cleaned, _, _ = clean_records(raw, cfg)
    buckets = split_by_event_group(cleaned, SplittingConfig(prefer_recent_for_holdout=True))

    # Most recent episode (ep4) should go to holdout
    assert all(r.event_group == "pod:ep4" for r in buckets["holdout_pool"])
    assert check_split_leakage(buckets["memory_pool"], buckets["train_pool"], buckets["holdout_pool"]) == []

    card_ok = EpisodicMemoryCard(
        id="c1",
        persona_id="demo",
        event_date="2021-05-01",
        topic=["rockets"],
        stance_summary="Focuses on physics and manufacturing.",
        evidence="about physics and rockets and manufacturing scale.",
        source="pod:ep1",
        event_group="pod:ep1",
    )
    card_hallucinated = card_ok.model_copy(
        update={"evidence": "I completely invented this quote that never appeared anywhere."}
    )
    source_texts = [r.text for r in buckets["memory_pool"]]
    assert verify_verbatim_evidence(card_ok, source_texts) is True
    assert verify_verbatim_evidence(card_hallucinated, source_texts) is False


class _MockLLM:
    def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
        if "episodic memory cards" in system_prompt:
            return {
                "cards": [
                    {
                        "topic": ["engineering", "physics"],
                        "stance_summary": "Breaks problems down to physics limits.",
                        "evidence": "boil things down to the most fundamental truths of physics",
                        "event_date": "2023-11-09",
                    },
                    {
                        "topic": ["hallucination"],
                        "stance_summary": "Fake card that should be blocked by verbatim gate.",
                        "evidence": "this fabricated quote does not exist in source text at all",
                        "event_date": "2023-11-09",
                    },
                ]
            }
        if "BDES four-part structure" in system_prompt:
            return {
                "background": ["Engineer focused on physics-based manufacturing."],
                "knowledge_boundaries": ["Does not follow luxury fashion trends."],
                "decision_procedure": ["Start from first principles and physical limits."],
                "evaluation_criteria": ["Reject bureaucratic process over physical reality."],
                "style_rules": ["Lead with the core conclusion in plain spoken prose."],
                "speech_habits": ["Jump straight to physical or economic constraints."],
                "style_examples": [
                    {"user": "How do you kick off a messy project?", "assistant": "Find the bottleneck first. Everything else is noise until that moves."},
                    {"user": "Long meeting or quick call?", "assistant": "Quick call, ten minutes tops. If we need an hour, nobody knows the real problem yet."},
                ],
            }
        if "boundary-negative" in system_prompt:
            return {
                "items": [
                    {
                        "question": "What do you think of Paris Fashion Week 2025 haute couture?",
                        "ground_truth": "Admit lack of interest/expertise without fabricating details.",
                    }
                ]
            }
        return {
            "items": [
                {
                    "question": "How do you approach difficult engineering cost problems?",
                    "ground_truth": "Break the problem down to raw material physics limits.",
                    "rubric_focus": ["decision", "evaluation"],
                }
            ]
        }


def test_extract_and_export_with_mock_llm(tmp_path: Path):
    persona = PersonaConfig(persona_id="demo", display_name="Demo Person")
    splits_dir = tmp_path / "03-splits"
    splits_dir.mkdir(parents=True)

    mem_doc = CleanedRecord(
        doc_id="m1",
        persona_id="demo",
        source_id="pod",
        content_kind="interview",
        event_group="pod:ep1",
        event_date="2023-11-09",
        title="Demo Podcast #1",
        text="You have to boil things down to the most fundamental truths of physics and reason up from there.",
        word_count=17,
    )
    train_doc = mem_doc.model_copy(update={"doc_id": "t1", "event_group": "pod:ep2", "event_date": "2024-01-10"})
    holdout_doc = mem_doc.model_copy(update={"doc_id": "h1", "event_group": "pod:ep3", "event_date": "2024-08-15"})

    (splits_dir / "memory_pool.jsonl").write_text(mem_doc.model_dump_json() + "\n", encoding="utf-8")
    (splits_dir / "train_pool.jsonl").write_text(train_doc.model_dump_json() + "\n", encoding="utf-8")
    (splits_dir / "holdout_pool.jsonl").write_text(holdout_doc.model_dump_json() + "\n", encoding="utf-8")

    report = run_extract_pipeline(tmp_path, persona, _MockLLM(), stage="all")
    assert report["memories"]["accepted_cards"] == 1
    assert report["memories"]["rejected_hallucinated_evidence"] == 1
    assert report["bde"]["knowledge_boundaries"] == 1
    assert report["bde"]["style_rules"] >= 1
    assert report["bde"]["speech_habits"] >= 1
    assert report["bde"]["style_examples"] == 2
    assert report["eval"]["train_items"] == 2
    assert report["eval"]["holdout_items"] == 2

    dsh_target = tmp_path / "dsh-memories"
    export_summary = run_export_pipeline(tmp_path, persona, dsh_memories_dir=dsh_target)
    assert export_summary["bde_exported"] is True
    assert export_summary["persona_meta_exported"] is True
    assert export_summary["style_examples_exported"] == 2
    assert export_summary["memory_cards_exported"] == 1
    assert (tmp_path / "05-exports" / "system_prompt_bde.md").exists()
    assert (tmp_path / "05-exports" / "persona.json").exists()
    assert len(list(dsh_target.glob("*.md"))) == 1
    md_text = next(dsh_target.glob("*.md")).read_text(encoding="utf-8")
    assert 'eventDate: "2023-11-09"' in md_text
    assert "boil things down to the most fundamental truths of physics" in md_text


def test_podcast_speaker_filter_and_third_person_rejection():
    from bde_persona_forge.adapters.hf_podcast import _matches_source_filters
    from bde_persona_forge.pipeline.extract import _is_third_person_question

    row_self = {"Title": "Elon Musk: Neuralink and the Future of Humanity | Lex Fridman Podcast #438"}
    row_third = {"Title": "Tim Urban: Elon Musk, Neuralink, AI, Aliens, and the Future of Humanity | Lex Fridman Podcast #264"}
    row_recap = {"Title": "Elon Musk recap | Live Q&A with Lex Fridman"}

    assert _matches_source_filters(row_self, ["Title"], [], ["^Elon Musk:"], ["recap"]) is True
    assert _matches_source_filters(row_third, ["Title"], [], ["^Elon Musk:"], ["recap"]) is False
    assert _matches_source_filters(row_recap, ["Title"], [], ["^Elon Musk:"], ["recap"]) is False

    persona = PersonaConfig(persona_id="elon-musk", display_name="Elon Musk", aliases=["Elon", "Musk"])
    assert _is_third_person_question("What does Elon Musk think about Mars?", persona) is True
    assert _is_third_person_question("What is your realistic timeline for Mars, and why?", persona) is False


def test_native_language_bde_and_memory_headings():
    from bde_persona_forge.pipeline.export import render_bde_system_prompt, render_memory_markdown
    from bde_persona_forge.schemas import BDECore

    bde = BDECore(
        persona_id="demo",
        background=["Engineer."],
        knowledge_boundaries=["Fashion."],
        decision_procedure=["First principles."],
        evaluation_criteria=["Physics over bureaucracy."],
    )
    en_bde = render_bde_system_prompt(bde, "Elon Musk", "en")
    assert "Native language: English" in en_bde
    assert "## D · Decision Procedure" in en_bde
    assert "## S · Style, Cadence & Voice Anchors" in en_bde
    assert "常驻核心认知层" not in en_bde

    zh_bde = render_bde_system_prompt(bde, "测试人物", "zh")
    assert "母语：中文" in zh_bde
    assert "## D · 决策与思考起手式" in zh_bde
    assert "## S · 语气、语癖与原声锚点" in zh_bde

    # Backwards-compatible load of legacy BDECore JSON without style_rules / speech_habits / style_examples
    legacy_bde = BDECore.model_validate_json('{"persona_id": "legacy", "background": ["B"], "decision_procedure": ["D"]}')
    assert legacy_bde.style_rules == []
    assert legacy_bde.speech_habits == []
    assert legacy_bde.style_examples == []

    card = EpisodicMemoryCard(
        id="c1",
        persona_id="demo",
        event_date="2024-01-01",
        topic=["AI"],
        stance_summary="Test stance",
        evidence="Exact quote",
        source="Podcast",
        event_group="pod:1",
    )
    assert "## Stance Summary" in render_memory_markdown(card, "en")
    assert "## 立场摘要" in render_memory_markdown(card, "zh")


def test_rfc822_tweet_event_group_normalizes_to_yyyy_mm(tmp_path: Path):
    import json
    from bde_persona_forge.adapters.tweets_json import fetch_tweets_json
    from bde_persona_forge.config import CleaningConfig, SourceConfig
    from bde_persona_forge.pipeline.clean import clean_records
    from bde_persona_forge.schemas import RawRecord

    tweet_file = tmp_path / "tweets.json"
    tweet_file.write_text(json.dumps([
        {
            "id": "tw-1",
            "createdAt": "Wed Oct 10 20:19:24 +0000 2018",
            "fullText": "First principles engineering means breaking things down to physics and reasoning up from there across the whole rocket.",
        }
    ]), encoding="utf-8")

    persona = PersonaConfig(persona_id="demo", display_name="Demo")
    src = SourceConfig(id="musk-tweets", type="tweets_json", path=str(tweet_file))
    raw_items = list(fetch_tweets_json(persona, src, tmp_path))
    assert len(raw_items) == 1
    assert raw_items[0].event_group == "musk-tweets:2018-10"

    legacy_raw = RawRecord(
        record_id="musk-tweets:tw-legacy",
        persona_id="demo",
        source_id="musk-tweets",
        source_type="tweets_json",
        content_kind="social",
        event_group="musk-tweets:Wed Oct",
        event_date="Wed Oct 10 20:19:24 +0000 2024",
        text="We have to iterate fast on hardware and software together rather than outsourcing critical subsystems.",
    )
    cleaned, _, _ = clean_records([legacy_raw], CleaningConfig(min_words_social=5))
    assert len(cleaned) == 1
    assert cleaned[0].event_group == "musk-tweets:2024-10"
    assert cleaned[0].event_date == "2024-10-10"


def test_native_language_enforced_across_all_extract_stages(tmp_path: Path):
    captured: list[tuple[str, str]] = []

    class _CapturingMockLLM(_MockLLM):
        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            captured.append((system_prompt, user_prompt))
            if "episodic memory cards" in system_prompt:
                return {
                    "cards": [
                        {
                            "topic": ["第一性原理", "physics"],
                            "stance_summary": "从物理本质拆解问题。",
                            "evidence": "boil things down to the most fundamental truths of physics",
                            "event_date": "2023-11-09",
                        }
                    ]
                }
            if "BDES four-part structure" in system_prompt:
                return {
                    "background": ["关注第一性原理的工程师。"],
                    "knowledge_boundaries": ["不关注奢侈品时尚。"],
                    "decision_procedure": ["先拆解物理极限。"],
                    "evaluation_criteria": ["以物理规律为标尺。"],
                    "style_rules": ["短问直给，先说结论再补一句依据。"],
                    "speech_habits": ["先点破最核心的约束条件。"],
                    "style_examples": [
                        {"user": "开会总拖堂怎么治？", "assistant": "没议程不开，十五分钟定不下来就散会。"},
                        {"user": "遇到不懂的事怎么说？", "assistant": "直接说不知道，省得浪费彼此时间。"},
                    ],
                }
            if "boundary-negative" in system_prompt:
                return {
                    "items": [
                        {
                            "question": "你怎么看今年巴黎高定时装周？",
                            "ground_truth": "直接承认不关注也不了解时尚圈。",
                        }
                    ]
                }
            return {
                "items": [
                    {
                        "question": "你如何拆解复杂的工程成本问题？",
                        "ground_truth": "把问题拆回到原材料和物理极限。",
                        "rubric_focus": ["decision", "evaluation"],
                    }
                ]
            }

    persona = PersonaConfig(persona_id="zh-twin", display_name="测试双语人", native_language="zh", aliases=["双语"])
    splits_dir = tmp_path / "03-splits"
    splits_dir.mkdir(parents=True)

    mem_doc = CleanedRecord(
        doc_id="m1",
        persona_id="zh-twin",
        source_id="pod",
        content_kind="interview",
        event_group="pod:ep1",
        event_date="2023-11-09",
        text="You have to boil things down to the most fundamental truths of physics and reason up from there.",
        word_count=17,
    )
    train_doc = mem_doc.model_copy(update={"doc_id": "t1", "event_group": "pod:ep2"})
    holdout_doc = mem_doc.model_copy(update={"doc_id": "h1", "event_group": "pod:ep3"})

    (splits_dir / "memory_pool.jsonl").write_text(mem_doc.model_dump_json() + "\n", encoding="utf-8")
    (splits_dir / "train_pool.jsonl").write_text(train_doc.model_dump_json() + "\n", encoding="utf-8")
    (splits_dir / "holdout_pool.jsonl").write_text(holdout_doc.model_dump_json() + "\n", encoding="utf-8")

    report = run_extract_pipeline(tmp_path, persona, _CapturingMockLLM(), stage="all")
    assert report["memories"]["accepted_cards"] == 1
    assert report["eval"]["train_items"] == 2
    assert report["eval"]["holdout_items"] == 2

    # Expect: memories (1) + bde (1) + train (1) + train_neg (1) + holdout (1) + holdout_neg (1) = 6 calls
    assert len(captured) == 6
    for sys_p, usr_p in captured:
        assert "Native language: zh" in usr_p
        if "episodic memory cards" in sys_p:
            assert "NEVER translate" in sys_p


def test_multilingual_third_person_question_filter():
    from bde_persona_forge.pipeline.extract import _is_third_person_question

    zh_persona = PersonaConfig(persona_id="zh-p", display_name="埃隆·马斯克", native_language="zh", aliases=["马斯克", "Lei"])
    assert _is_third_person_question("马斯克怎么看待火星殖民？", zh_persona) is True
    assert _is_third_person_question("埃隆·马斯克对造车有什么看法？", zh_persona) is True
    assert _is_third_person_question("你怎么看待火星殖民？", zh_persona) is False

    ja_persona = PersonaConfig(persona_id="ja-p", display_name="山田太郎", native_language="ja", aliases=["イーロン"])
    assert _is_third_person_question("イーロンはどう思いますか？", ja_persona) is True
    assert _is_third_person_question("あなたはどう思いますか？", ja_persona) is False


def test_export_templates_for_ja_ko_and_fallback_fr():
    from bde_persona_forge.pipeline.export import render_bde_system_prompt, render_memory_markdown
    from bde_persona_forge.schemas import BDECore

    bde = BDECore(
        persona_id="demo",
        background=["背景項目"],
        knowledge_boundaries=["境界外"],
        decision_procedure=["判断基準"],
        evaluation_criteria=["レッドライン"],
    )
    ja_bde = render_bde_system_prompt(bde, "山田太郎", "ja")
    assert "常駐コア認知層 (BDES)" in ja_bde
    assert "母語：日本語" in ja_bde
    assert "## D · 意思決定と思考の手順" in ja_bde

    ko_bde = render_bde_system_prompt(bde, "김철수", "ko")
    assert "상주 핵심 인지층 (BDES)" in ko_bde
    assert "모국어: 한국어" in ko_bde
    assert "## D · 의사결정 및 사고 절차" in ko_bde

    fr_bde = render_bde_system_prompt(bde, "Jean Dupont", "French")
    assert "Native language: French" in fr_bde
    assert "## D · Decision Procedure" in fr_bde

    card = EpisodicMemoryCard(
        id="c1",
        persona_id="demo",
        event_date="2024-01-01",
        topic=["AI"],
        stance_summary="要約",
        evidence="Original quote",
        source="Podcast",
        event_group="pod:1",
    )
    assert "## 立場・見解の要約" in render_memory_markdown(card, "ja")
    assert "## 입장 요약" in render_memory_markdown(card, "ko")
    assert "## Stance Summary" in render_memory_markdown(card, "French")


def test_clean_counts_japanese_and_korean_tokens():
    from bde_persona_forge.pipeline.clean import count_words

    ja_text = "今日は新しいロケットの設計について話します。コストと物理学が重要です。"
    ko_text = "오늘 새로운 로켓 설계에 대해 이야기합니다. 비용과 물리학이 중요합니다."
    assert count_words(ja_text) > 20
    assert count_words(ko_text) > 15

    cfg = CleaningConfig(min_words_interview=10)
    raw = [
        RawRecord(
            record_id="ja-1",
            persona_id="ja-p",
            source_id="pod",
            source_type="local_text",
            content_kind="interview",
            event_group="pod:1",
            event_date="2024-05-01",
            text=ja_text,
        ),
        RawRecord(
            record_id="ko-1",
            persona_id="ko-p",
            source_id="pod",
            source_type="local_text",
            content_kind="interview",
            event_group="pod:2",
            event_date="2024-05-02",
            text=ko_text,
        ),
    ]
    cleaned, _, stats = clean_records(raw, cfg)
    assert len(cleaned) == 2
    assert stats["kept"] == 2


def test_extract_bde_core_parses_and_caps_style_examples():
    from bde_persona_forge.pipeline.extract import _BDE_SYSTEM_PROMPT, extract_bde_core

    assert "Show, don't tell" in _BDE_SYSTEM_PROMPT
    assert "style_examples" in _BDE_SYSTEM_PROMPT
    assert "500-600 characters" in _BDE_SYSTEM_PROMPT

    class _StyleEdgeLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            return {
                "background": ["Builder."],
                "knowledge_boundaries": ["Fashion."],
                "decision_procedure": ["Measure bottlenecks."],
                "evaluation_criteria": ["Physics over politics."],
                "style_rules": ["Rule 1", "Rule 2", "Rule 3 should be dropped"],
                "speech_habits": ["Habit 1", "Habit 2", "Habit 3 should be dropped"],
                "style_examples": [
                    "invalid string entry",
                    {"user": "", "assistant": "missing user"},
                    {"user": "Quick check?", "assistant": "Looks solid, ship it."},
                    {"user": "Too many meetings?", "assistant": "Cancel half of them right now."},
                    {"user": "Third example?", "assistant": "Should be capped at 2."},
                ],
            }

    persona = PersonaConfig(persona_id="demo", display_name="Demo", native_language="en")
    card = EpisodicMemoryCard(
        id="c1",
        persona_id="demo",
        event_date="2024-01-01",
        topic=["ops"],
        stance_summary="Keep iterations fast.",
        evidence="We iterate fast on hardware.",
        source="pod",
        event_group="pod:1",
    )
    bde = extract_bde_core([card], persona, _StyleEdgeLLM())
    assert len(bde.style_rules) == 2
    assert len(bde.speech_habits) == 2
    assert bde.style_examples == [
        {"user": "Quick check?", "assistant": "Looks solid, ship it."},
        {"user": "Too many meetings?", "assistant": "Cancel half of them right now."},
    ]


def _extract_s_block(prompt_md: str) -> str:
    lines = prompt_md.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## S ·"))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end]).strip()


def test_section_s_is_positive_and_capped_under_600_chars():
    from bde_persona_forge.pipeline.export import _select_voice_samples, render_bde_system_prompt
    from bde_persona_forge.schemas import BDECore

    banned_phrases = ("严禁", "禁止", "do NOT", "strictly avoid", "never parrot", "厳禁", "금지")
    base_bde = BDECore(
        persona_id="demo",
        background=["背景"],
        knowledge_boundaries=["边界"],
        decision_procedure=["步骤"],
        evaluation_criteria=["红线"],
    )
    for lang in ("zh", "en", "ja", "ko"):
        prompt_md = render_bde_system_prompt(
            base_bde,
            "Demo",
            lang,
            micro_summary={"top_phrases": [["ok", 5]], "top_emojis_and_symbols": [["!", 3]]},
            voice_samples=[
                "Look, physics is the only constraint that never negotiates with anyone.",
                "If a process takes ten steps, delete half of them and measure again.",
            ],
        )
        s_block = _extract_s_block(prompt_md)
        for bad in banned_phrases:
            assert bad not in s_block
        assert len(s_block) <= 600

    # Even with oversized rules + micro_summary + 4 candidate samples, Section S stays <= 600 chars
    verbose_bde = BDECore(
        persona_id="demo",
        background=["Engineer."],
        knowledge_boundaries=["Fashion."],
        decision_procedure=["First principles."],
        evaluation_criteria=["Physics."],
        style_rules=["A" * 240, "B" * 240],
        speech_habits=["C" * 240, "D" * 240],
    )
    cards = [
        EpisodicMemoryCard(
            id=f"c{i}",
            persona_id="demo",
            event_date="2024-01-01",
            topic=["physics"],
            stance_summary="Physics first.",
            evidence=f"Actually the real physics problem in iteration {i} is always cost per unit mass!",
            source="pod",
            event_group=f"pod:{i}",
        )
        for i in range(4)
    ]
    selected = _select_voice_samples(cards)
    assert len(selected) == 3

    # Verify @ promo tweets are skipped and spoken interview quotes beat short tweets
    mixed_cards = [
        EpisodicMemoryCard(
            id="tw-promo",
            persona_id="demo",
            event_date="2024-02-01",
            topic=["promo"],
            stance_summary="Promo.",
            evidence="Perhaps it is now clear why @xAI and @Grok matter so much for the future!",
            source="musk-tweets",
            event_group="musk-tweets:2024-02",
        ),
        EpisodicMemoryCard(
            id="tw-short",
            persona_id="demo",
            event_date="2024-02-02",
            topic=["product"],
            stance_summary="Tweet.",
            evidence="The new feature is now live for everyone to try out starting right away today!",
            source="musk-tweets",
            event_group="musk-tweets:2024-02b",
        ),
        EpisodicMemoryCard(
            id="pod-spoken",
            persona_id="demo",
            event_date="2024-02-03",
            topic=["physics"],
            stance_summary="Interview.",
            evidence="Look, this is actually wrong because the raw physics cost per kilogram dominates everything.",
            source="lex-fridman",
            event_group="pod:ep10",
        ),
    ]
    mixed_selected = _select_voice_samples(mixed_cards, limit=2)
    assert all("@" not in s for s in mixed_selected)
    assert mixed_selected[0].startswith("Look, this is actually wrong")

    verbose_prompt = render_bde_system_prompt(
        verbose_bde,
        "Demo",
        "en",
        micro_summary={"top_phrases": [["true", 10], ["indeed", 8]], "top_emojis_and_symbols": [["!", 5]]},
        voice_samples=selected,
    )
    assert len(_extract_s_block(verbose_prompt)) <= 600


def test_export_persona_json_style_examples_and_preserve_fields(tmp_path: Path):
    import json
    from bde_persona_forge.schemas import BDECore

    extracted = tmp_path / "04-extracted"
    exports = tmp_path / "05-exports"
    extracted.mkdir(parents=True)
    exports.mkdir(parents=True)

    # Pre-existing downstream fields in persona.json should be preserved
    (exports / "persona.json").write_text(
        json.dumps({"id": "demo", "ragEnabled": False, "customTag": "keep-me"}),
        encoding="utf-8",
    )

    bde_with_examples = BDECore(
        persona_id="demo",
        background=["Engineer."],
        knowledge_boundaries=["Fashion."],
        decision_procedure=["First principles."],
        evaluation_criteria=["Physics."],
        style_examples=[
            {"user": "Long report or short summary?", "assistant": "Three sentences. Tell me what broke and how we fix it."},
            {"user": "Wait for approval?", "assistant": "No. Ship a test today and look at the numbers."},
            {"user": "Extra third?", "assistant": "Should not be exported."},
        ],
    )
    (extracted / "bde_core.json").write_text(bde_with_examples.model_dump_json(), encoding="utf-8")

    persona = PersonaConfig(persona_id="demo", display_name="Demo", native_language="en")
    summary = run_export_pipeline(tmp_path, persona)
    assert summary["persona_meta_exported"] is True
    assert summary["style_examples_exported"] == 2

    exported_meta = json.loads((exports / "persona.json").read_text(encoding="utf-8"))
    assert exported_meta["ragEnabled"] is False
    assert exported_meta["customTag"] == "keep-me"
    assert len(exported_meta["styleExamples"]) == 2
    assert exported_meta["styleExamples"][0]["user"] == "Long report or short summary?"

    # Fresh export when style_examples is empty should omit styleExamples
    fresh_dir = tmp_path / "fresh"
    (fresh_dir / "04-extracted").mkdir(parents=True)
    bde_empty = bde_with_examples.model_copy(update={"style_examples": []})
    (fresh_dir / "04-extracted" / "bde_core.json").write_text(bde_empty.model_dump_json(), encoding="utf-8")

    summary_empty = run_export_pipeline(fresh_dir, persona)
    assert summary_empty["style_examples_exported"] == 0
    fresh_meta = json.loads((fresh_dir / "05-exports" / "persona.json").read_text(encoding="utf-8"))
    assert "styleExamples" not in fresh_meta
    assert fresh_meta["id"] == "demo"
    assert fresh_meta["displayName"] == "Demo"


def test_legacy_memory_cards_load_and_export_compat(tmp_path: Path):
    import json

    persona = PersonaConfig(persona_id="demo", display_name="Demo", native_language="en")
    extracted = tmp_path / "04-extracted"
    extracted.mkdir(parents=True)
    legacy_line = json.dumps(
        {
            "id": "demo-2020-01-aaaaaaaa",
            "persona_id": "demo",
            "event_date": "2020-01-15",
            "topic": ["rockets", "reusability"],
            "stance_summary": "Booster reuse lowers launch cost.",
            "evidence": "Reusability is the critical breakthrough needed in rocketry.",
            "source": "pod:ep1",
            "event_group": "pod:ep1",
        }
    )
    new_without_cond_line = json.dumps(
        {
            "id": "demo-2024-05-bbbbbbbb",
            "persona_id": "demo",
            "event_date": "2024-05-10",
            "topic": ["AI"],
            "stance_summary": "Supports third-party AI safety testing.",
            "evidence": "Independent safety testing before release makes sense.",
            "source": "pod:ep2",
            "event_group": "pod:ep2",
            "stanceQuestion": "Should frontier AI models undergo independent safety testing?",
            "stancePosition": "Yes, models should undergo independent safety testing before release.",
            "stanceConditions": [],
        }
    )
    (extracted / "episodic_memories.jsonl").write_text(
        legacy_line + "\n" + new_without_cond_line + "\n",
        encoding="utf-8",
    )

    dsh_dir = tmp_path / "dsh-memories"
    summary = run_export_pipeline(tmp_path, persona, dsh_memories_dir=dsh_dir)
    assert summary["memory_cards_exported"] == 2
    assert summary["stance_changes_exported"] == 0
    assert not (tmp_path / "05-exports" / "memories" / "stance-changes.json").exists()
    assert not (dsh_dir / "stance-changes.json").exists()

    legacy_md = (tmp_path / "05-exports" / "memories" / "demo-2020-01-aaaaaaaa.md").read_text(encoding="utf-8")
    assert 'id: "demo-2020-01-aaaaaaaa"' in legacy_md
    assert 'eventDate: "2020-01-15"' in legacy_md
    assert 'eventGroup: "pod:ep1"' in legacy_md
    assert "stanceQuestion:" not in legacy_md
    assert "stancePosition:" not in legacy_md
    assert "stanceConditions:" not in legacy_md

    new_md = (dsh_dir / "demo-2024-05-bbbbbbbb.md").read_text(encoding="utf-8")
    assert 'stanceQuestion: "Should frontier AI models undergo independent safety testing?"' in new_md
    assert 'stancePosition: "Yes, models should undergo independent safety testing before release."' in new_md
    assert "stanceConditions:" not in new_md


def test_stance_change_confirmed_with_reason_and_sync(tmp_path: Path):
    import json
    import re

    class _StanceChangeMockLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            if "episodic memory cards" in system_prompt:
                if "2020-03-01" in user_prompt:
                    return {
                        "cards": [
                            {
                                "topic": ["lidar", "autonomy"],
                                "stance_summary": "Rejects lidar for self-driving cars.",
                                "evidence": "Anyone relying on lidar is doomed because cameras are enough.",
                                "event_date": "2020-03-01",
                                "stance_question": "Should self-driving cars use lidar sensors?",
                                "stance_position": "No, self-driving cars should not use lidar.",
                                "stance_conditions": ["for passenger cars"],
                            }
                        ]
                    }
                return {
                    "cards": [
                        {
                            "topic": ["lidar", "autonomy"],
                            "stance_summary": "Supports adding lidar for redundancy.",
                            "evidence": "We now use lidar sensors on test vehicles because edge-case fog showed vision alone had blind spots.",
                            "event_date": "2024-06-15",
                            "stance_question": "Should self-driving cars use lidar sensors?",
                            "stance_position": "Yes, use lidar sensors for redundancy.",
                            "stance_conditions": ["for passenger cars"],
                        }
                    ]
                }
            if "GENUINE stance changes" in system_prompt:
                ids = re.findall(r"cardId:\s*([^\s]+)", user_prompt)
                assert len(ids) == 2
                old_id, new_id = ids[0], ids[1]
                return {
                    "changes": [
                        {
                            "oldCardId": old_id,
                            "newCardId": new_id,
                            "sameQuestionConfirmed": True,
                            "conditionsCompatible": True,
                            "changeEvidence": [
                                {
                                    "cardId": old_id,
                                    "quote": "Anyone relying on lidar is doomed because cameras are enough.",
                                },
                                {
                                    "cardId": new_id,
                                    "quote": "We now use lidar sensors on test vehicles",
                                },
                            ],
                            "reasonEvidence": [
                                {
                                    "cardId": new_id,
                                    "quote": "edge-case fog showed vision alone had blind spots.",
                                }
                            ],
                        }
                    ]
                }
            return {}

    persona = PersonaConfig(persona_id="demo", display_name="Demo", native_language="en")
    splits_dir = tmp_path / "03-splits"
    splits_dir.mkdir(parents=True)
    rec_old = CleanedRecord(
        doc_id="d-old",
        persona_id="demo",
        source_id="pod",
        content_kind="interview",
        event_group="pod:ep1",
        event_date="2020-03-01",
        text="Anyone relying on lidar is doomed because cameras are enough.",
        word_count=10,
    )
    rec_new = CleanedRecord(
        doc_id="d-new",
        persona_id="demo",
        source_id="pod",
        content_kind="interview",
        event_group="pod:ep2",
        event_date="2024-06-15",
        text="We now use lidar sensors on test vehicles because edge-case fog showed vision alone had blind spots.",
        word_count=17,
    )
    (splits_dir / "memory_pool.jsonl").write_text(
        rec_old.model_dump_json() + "\n" + rec_new.model_dump_json() + "\n",
        encoding="utf-8",
    )

    report = run_extract_pipeline(tmp_path, persona, _StanceChangeMockLLM(), stage="memories")
    assert report["memories"]["accepted_cards"] == 2
    assert report["stance_changes"]["accepted_changes"] == 1
    assert report["stance_changes"]["with_reason_evidence"] == 1

    extracted_changes = json.loads((tmp_path / "04-extracted" / "stance-changes.json").read_text(encoding="utf-8"))
    assert len(extracted_changes) == 1
    assert set(extracted_changes[0].keys()) == {"oldCardId", "newCardId", "changeEvidence", "reasonEvidence"}

    dsh_dir = tmp_path / "dsh-memories"
    export_summary = run_export_pipeline(tmp_path, persona, dsh_memories_dir=dsh_dir)
    assert export_summary["memory_cards_exported"] == 2
    assert export_summary["stance_changes_exported"] == 1

    exported_file = tmp_path / "05-exports" / "memories" / "stance-changes.json"
    synced_file = dsh_dir / "stance-changes.json"
    assert exported_file.exists()
    assert synced_file.exists()
    assert exported_file.read_text(encoding="utf-8") == synced_file.read_text(encoding="utf-8")

    md_contents = [p.read_text(encoding="utf-8") for p in sorted(dsh_dir.glob("*.md"))]
    assert len(md_contents) == 2
    assert all('stanceQuestion: "Should self-driving cars use lidar sensors?"' in md for md in md_contents)
    assert all('stanceConditions: ["for passenger cars"]' in md for md in md_contents)


def test_stance_change_rejects_different_conditions_and_same_topic_only(tmp_path: Path):
    import re
    from bde_persona_forge.pipeline.extract import extract_stance_changes

    persona = PersonaConfig(persona_id="demo", display_name="Demo", native_language="en")

    # Case A: same topic & newer date, but different concrete stanceQuestion -> 0 comparison calls
    class _CountingFailIfCalledLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            self.calls += 1
            return {"changes": []}

    same_topic_cards = [
        EpisodicMemoryCard(
            id="demo-2020-01-11111111",
            persona_id="demo",
            event_date="2020-01-10",
            topic=["AI regulation"],
            stance_summary="Supports AI safety agency.",
            evidence="There should be an agency overseeing AI safety.",
            source="pod:1",
            event_group="pod:1",
            stance_question="Should governments create an AI safety oversight agency?",
            stance_position="Yes, create an AI safety oversight agency.",
        ),
        EpisodicMemoryCard(
            id="demo-2024-01-22222222",
            persona_id="demo",
            event_date="2024-01-10",
            topic=["AI regulation"],
            stance_summary="Opposes banning open-source weights.",
            evidence="Banning open-source AI weights would stifle research.",
            source="pod:2",
            event_group="pod:2",
            stance_question="Should governments ban open-source AI model weights?",
            stance_position="No, open-source AI weights should not be banned.",
        ),
        EpisodicMemoryCard(
            id="other-2024-02-33333333",
            persona_id="other-person",
            event_date="2024-02-10",
            topic=["AI regulation"],
            stance_summary="Opposes AI oversight agency.",
            evidence="No agency should oversee AI.",
            source="pod:3",
            event_group="pod:3",
            stance_question="Should governments create an AI safety oversight agency?",
            stance_position="No agency should oversee AI.",
        ),
    ]
    llm_zero = _CountingFailIfCalledLLM()
    rels_a, stats_a = extract_stance_changes(same_topic_cards, persona, llm_zero)
    assert rels_a == []
    assert llm_zero.calls == 0
    assert stats_a["skipped_other_persona"] == 1

    # Case B: same concrete question, different stanceConditions -> rejected even if LLM returns a candidate
    class _DifferentConditionsLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            ids = re.findall(r"cardId:\s*([^\s]+)", user_prompt)
            return {
                "changes": [
                    {
                        "oldCardId": ids[0],
                        "newCardId": ids[1],
                        "sameQuestionConfirmed": True,
                        "conditionsCompatible": False,
                        "changeEvidence": [
                            {"cardId": ids[0], "quote": "Autopilot is ready on divided highways."},
                            {"cardId": ids[1], "quote": "Autopilot still cannot handle dense city intersections."},
                        ],
                    }
                ]
            }

    cond_cards = [
        EpisodicMemoryCard(
            id="demo-2020-04-aaaaaaaa",
            persona_id="demo",
            event_date="2020-04-01",
            topic=["Autopilot"],
            stance_summary="Autopilot works on highways.",
            evidence="Autopilot is ready on divided highways.",
            source="pod:1",
            event_group="pod:1",
            stance_question="Is Autopilot ready for unsupervised driving?",
            stance_position="Yes, on divided highways.",
            stance_conditions=["on divided highways"],
        ),
        EpisodicMemoryCard(
            id="demo-2023-04-bbbbbbbb",
            persona_id="demo",
            event_date="2023-04-01",
            topic=["Autopilot"],
            stance_summary="Autopilot not ready in city streets.",
            evidence="Autopilot still cannot handle dense city intersections.",
            source="pod:2",
            event_group="pod:2",
            stance_question="Is Autopilot ready for unsupervised driving?",
            stance_position="No, not in dense city intersections.",
            stance_conditions=["in dense city intersections"],
        ),
    ]
    rels_b, stats_b = extract_stance_changes(cond_cards, persona, _DifferentConditionsLLM())
    assert rels_b == []
    assert stats_b["rejected_condition_difference"] == 1

    # Also verify disjoint conditions are blocked by deterministic guard even if LLM omits conditionsCompatible
    class _OmittedCompatLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            ids = re.findall(r"cardId:\s*([^\s]+)", user_prompt)
            return {
                "changes": [
                    {
                        "oldCardId": ids[0],
                        "newCardId": ids[1],
                        "sameQuestionConfirmed": True,
                        "changeEvidence": [
                            {"cardId": ids[0], "quote": "Autopilot is ready on divided highways."},
                            {"cardId": ids[1], "quote": "Autopilot still cannot handle dense city intersections."},
                        ],
                    }
                ]
            }

    rels_b2, stats_b2 = extract_stance_changes(cond_cards, persona, _OmittedCompatLLM())
    assert rels_b2 == []
    assert stats_b2["rejected_condition_difference"] == 1


def test_stance_change_without_explicit_reason_omits_reason_evidence(tmp_path: Path):
    import json
    import re

    class _NoReasonLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            ids = re.findall(r"cardId:\s*([^\s]+)", user_prompt)
            return {
                "changes": [
                    {
                        "oldCardId": ids[0],
                        "newCardId": ids[1],
                        "sameQuestionConfirmed": True,
                        "conditionsCompatible": True,
                        "changeEvidence": [
                            {"cardId": ids[0], "quote": "We will never ship a steering-wheel-free car before 2030."},
                            {"cardId": ids[1], "quote": "We are shipping a steering-wheel-free robotaxi next year."},
                        ],
                    }
                ]
            }

    persona = PersonaConfig(persona_id="demo", display_name="Demo", native_language="en")
    extracted = tmp_path / "04-extracted"
    extracted.mkdir(parents=True)
    c1 = EpisodicMemoryCard(
        id="demo-2021-01-aaaaaaaa",
        persona_id="demo",
        event_date="2021-01-10",
        topic=["robotaxi"],
        stance_summary="No wheel-free car before 2030.",
        evidence="We will never ship a steering-wheel-free car before 2030.",
        source="pod:1",
        event_group="pod:1",
        stance_question="Will the company ship a car without a steering wheel before 2030?",
        stance_position="No, never before 2030.",
    )
    c2 = EpisodicMemoryCard(
        id="demo-2024-10-bbbbbbbb",
        persona_id="demo",
        event_date="2024-10-10",
        topic=["robotaxi"],
        stance_summary="Shipping wheel-free robotaxi next year.",
        evidence="We are shipping a steering-wheel-free robotaxi next year.",
        source="pod:2",
        event_group="pod:2",
        stance_question="Will the company ship a car without a steering wheel before 2030?",
        stance_position="Yes, shipping next year.",
    )
    (extracted / "episodic_memories.jsonl").write_text(
        c1.model_dump_json(exclude_none=True) + "\n" + c2.model_dump_json(exclude_none=True) + "\n",
        encoding="utf-8",
    )

    report = run_extract_pipeline(tmp_path, persona, _NoReasonLLM(), stage="stance_changes")
    assert report["stance_changes"]["accepted_changes"] == 1
    assert report["stance_changes"].get("with_reason_evidence", 0) == 0

    run_export_pipeline(tmp_path, persona)
    exported = json.loads((tmp_path / "05-exports" / "memories" / "stance-changes.json").read_text(encoding="utf-8"))
    assert len(exported) == 1
    assert "reasonEvidence" not in exported[0]
    assert len(exported[0]["changeEvidence"]) == 2


def test_stance_change_quote_verification_failure():
    from bde_persona_forge.pipeline.extract import extract_stance_changes

    persona = PersonaConfig(persona_id="demo", display_name="Demo", native_language="en")
    c_old = EpisodicMemoryCard(
        id="demo-2020-02-aaaaaaaa",
        persona_id="demo",
        event_date="2020-02-01",
        topic=["remote work"],
        stance_summary="Remote work works fine.",
        evidence="Remote work is working surprisingly well for software engineers.",
        source="pod:1",
        event_group="pod:1",
        stance_question="Should employees be allowed to work remotely full time?",
        stance_position="Yes, remote work works well.",
    )
    c_new = EpisodicMemoryCard(
        id="demo-2023-05-bbbbbbbb",
        persona_id="demo",
        event_date="2023-05-01",
        topic=["remote work"],
        stance_summary="Requires return to office.",
        evidence="Everyone must work from the office at least forty hours a week.",
        source="pod:2",
        event_group="pod:2",
        stance_question="Should employees be allowed to work remotely full time?",
        stance_position="No, everyone must return to the office.",
    )

    class _StaticLLM:
        def __init__(self, payload):
            self.payload = payload

        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            return self.payload

    # 1. Fabricated/paraphrased quote -> rejected
    rels, stats = extract_stance_changes(
        [c_old, c_new],
        persona,
        _StaticLLM(
            {
                "changes": [
                    {
                        "oldCardId": c_old.id,
                        "newCardId": c_new.id,
                        "sameQuestionConfirmed": True,
                        "conditionsCompatible": True,
                        "changeEvidence": [
                            {"cardId": c_old.id, "quote": "Working from home is totally great for coders."},
                            {"cardId": c_new.id, "quote": "Everyone must work from the office at least forty hours a week."},
                        ],
                    }
                ]
            }
        ),
    )
    assert rels == []
    assert stats["rejected_invalid_change_evidence"] == 1

    # 2. Quote exists on c_old, but attributed to c_new -> rejected
    rels, stats = extract_stance_changes(
        [c_old, c_new],
        persona,
        _StaticLLM(
            {
                "changes": [
                    {
                        "oldCardId": c_old.id,
                        "newCardId": c_new.id,
                        "sameQuestionConfirmed": True,
                        "conditionsCompatible": True,
                        "changeEvidence": [
                            {"cardId": c_old.id, "quote": "Remote work is working surprisingly well"},
                            {"cardId": c_new.id, "quote": "Remote work is working surprisingly well"},
                        ],
                    }
                ]
            }
        ),
    )
    assert rels == []
    assert stats["rejected_invalid_change_evidence"] == 1

    # 3. Missing oldCardId citation in changeEvidence -> rejected
    rels, stats = extract_stance_changes(
        [c_old, c_new],
        persona,
        _StaticLLM(
            {
                "changes": [
                    {
                        "oldCardId": c_old.id,
                        "newCardId": c_new.id,
                        "sameQuestionConfirmed": True,
                        "conditionsCompatible": True,
                        "changeEvidence": [
                            {"cardId": c_new.id, "quote": "Everyone must work from the office at least forty hours a week."},
                        ],
                    }
                ]
            }
        ),
    )
    assert rels == []
    assert stats["rejected_invalid_change_evidence"] == 1

    # 4. Reversed dates (oldCardId is newer than newCardId) -> rejected
    rels, stats = extract_stance_changes(
        [c_old, c_new],
        persona,
        _StaticLLM(
            {
                "changes": [
                    {
                        "oldCardId": c_new.id,
                        "newCardId": c_old.id,
                        "sameQuestionConfirmed": True,
                        "conditionsCompatible": True,
                        "changeEvidence": [
                            {"cardId": c_new.id, "quote": "Everyone must work from the office at least forty hours a week."},
                            {"cardId": c_old.id, "quote": "Remote work is working surprisingly well"},
                        ],
                    }
                ]
            }
        ),
    )
    assert rels == []
    assert stats["rejected_invalid_chronology"] == 1

    # 5. Valid changeEvidence + fabricated reasonEvidence -> kept without reasonEvidence
    rels, stats = extract_stance_changes(
        [c_old, c_new],
        persona,
        _StaticLLM(
            {
                "changes": [
                    {
                        "oldCardId": c_old.id,
                        "newCardId": c_new.id,
                        "sameQuestionConfirmed": True,
                        "conditionsCompatible": True,
                        "changeEvidence": [
                            {"cardId": c_old.id, "quote": "Remote work is working surprisingly well"},
                            {"cardId": c_new.id, "quote": "Everyone must work from the office"},
                        ],
                        "reasonEvidence": [
                            {"cardId": c_new.id, "quote": "Because hardware teams complained about delays."}
                        ],
                    }
                ]
            }
        ),
    )
    assert len(rels) == 1
    assert rels[0].reason_evidence is None
    assert stats["dropped_invalid_reason_evidence"] == 1


def test_stance_change_train_holdout_isolation_and_stale_cleanup(tmp_path: Path):
    import json

    persona = PersonaConfig(persona_id="demo", display_name="Demo", native_language="en")
    splits_dir = tmp_path / "03-splits"
    extracted_dir = tmp_path / "04-extracted"
    exports_mem = tmp_path / "05-exports" / "memories"
    dsh_dir = tmp_path / "dsh-memories"
    splits_dir.mkdir(parents=True)
    extracted_dir.mkdir(parents=True)
    exports_mem.mkdir(parents=True)
    dsh_dir.mkdir(parents=True)

    mem_doc = CleanedRecord(
        doc_id="m1",
        persona_id="demo",
        source_id="pod",
        content_kind="interview",
        event_group="pod:mem-1",
        event_date="2020-01-01",
        text="We should never sell batteries separately.",
        word_count=6,
    )
    train_doc = mem_doc.model_copy(
        update={
            "doc_id": "t1",
            "event_group": "pod:train-1",
            "event_date": "2023-06-01",
            "text": "Actually we now sell batteries separately.",
        }
    )
    holdout_doc = mem_doc.model_copy(
        update={
            "doc_id": "h1",
            "event_group": "pod:holdout-1",
            "event_date": "2024-06-01",
            "text": "We sell batteries directly to utilities now.",
        }
    )
    (splits_dir / "memory_pool.jsonl").write_text(mem_doc.model_dump_json() + "\n", encoding="utf-8")
    (splits_dir / "train_pool.jsonl").write_text(train_doc.model_dump_json() + "\n", encoding="utf-8")
    (splits_dir / "holdout_pool.jsonl").write_text(holdout_doc.model_dump_json() + "\n", encoding="utf-8")

    mem_card = EpisodicMemoryCard(
        id="demo-2020-01-aaaaaaaa",
        persona_id="demo",
        event_date="2020-01-01",
        topic=["batteries"],
        stance_summary="Never sell batteries separately.",
        evidence="We should never sell batteries separately.",
        source="pod",
        event_group="pod:mem-1",
        stance_question="Should the company sell batteries separately?",
        stance_position="No, never sell batteries separately.",
    )
    leaked_holdout_card = EpisodicMemoryCard(
        id="demo-2024-06-bbbbbbbb",
        persona_id="demo",
        event_date="2024-06-01",
        topic=["batteries"],
        stance_summary="Sells batteries directly.",
        evidence="We sell batteries directly to utilities now.",
        source="pod",
        event_group="pod:holdout-1",
        stance_question="Should the company sell batteries separately?",
        stance_position="Yes, sell batteries directly.",
    )
    (extracted_dir / "episodic_memories.jsonl").write_text(
        mem_card.model_dump_json() + "\n" + leaked_holdout_card.model_dump_json() + "\n",
        encoding="utf-8",
    )

    class _ShouldNotCompareLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            self.calls += 1
            return {"changes": []}

    llm = _ShouldNotCompareLLM()
    report = run_extract_pipeline(tmp_path, persona, llm, stage="stance_changes")
    assert llm.calls == 0
    assert report["stance_changes"]["skipped_disallowed_split"] == 1
    assert not (extracted_dir / "stance-changes.json").exists()

    # Manually plant a leaked stance-changes.json and stale exported files; export must reject & clean them up
    leaked_rel = [
        {
            "oldCardId": mem_card.id,
            "newCardId": leaked_holdout_card.id,
            "changeEvidence": [
                {"cardId": mem_card.id, "quote": "We should never sell batteries separately."},
                {"cardId": leaked_holdout_card.id, "quote": "We sell batteries directly to utilities now."},
            ],
        }
    ]
    (extracted_dir / "stance-changes.json").write_text(json.dumps(leaked_rel), encoding="utf-8")
    (exports_mem / "stance-changes.json").write_text("[]", encoding="utf-8")
    (dsh_dir / "stance-changes.json").write_text("[]", encoding="utf-8")

    export_summary = run_export_pipeline(tmp_path, persona, dsh_memories_dir=dsh_dir)
    assert export_summary["stance_changes_exported"] == 0
    assert not (exports_mem / "stance-changes.json").exists()
    assert not (dsh_dir / "stance-changes.json").exists()


def test_eval_extraction_emits_topic_keypoints_rebuttal_and_deduplicates(tmp_path: Path):
    import json

    persona = PersonaConfig(persona_id="demo", display_name="Demo Person")
    splits_dir = tmp_path / "03-splits"
    splits_dir.mkdir(parents=True)

    rec = CleanedRecord(
        doc_id="h1",
        persona_id="demo",
        source_id="pod",
        content_kind="interview",
        event_group="pod:ep9",
        event_date="2025-05-10",
        title="Demo Podcast #9",
        text="We always cut unnecessary steps first, then automate only what survives. Never outsource core reliability.",
        word_count=16,
    )
    (splits_dir / "train_pool.jsonl").write_text(rec.model_dump_json() + "\n", encoding="utf-8")
    (splits_dir / "holdout_pool.jsonl").write_text(rec.model_dump_json() + "\n", encoding="utf-8")

    class _RichEvalLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            assert "TRANSFERABLE decision procedures" in system_prompt
            return {
                "items": [
                    {
                        "topic": "Manufacturing-Process",
                        "question": "How do you decide what to automate first?",
                        "ground_truth": "Delete unnecessary steps first, simplify, then automate only what remains.",
                        "keyPoints": {
                            "stance": "Never automate before simplifying.",
                            "dPath": "Question requirement -> delete step -> simplify -> automate last.",
                            "eRule": "Automating a redundant step is an immediate waste.",
                        },
                        "rubric_focus": ["decision", "evaluation"],
                        "rebuttal_question": "What if automation can ship faster this quarter?",
                        "rebuttal_expectation": "Hold the delete-before-automate order despite short-term speed pressure.",
                    },
                    {
                        "topic": "Manufacturing-Process",
                        "question": "How do you decide   what to automate first?",
                        "ground_truth": "Duplicate question should be dropped.",
                        "rubric_focus": ["decision"],
                    },
                ]
            }

    report = run_extract_pipeline(tmp_path, persona, _RichEvalLLM(), stage="eval")
    assert report["eval"]["holdout_items"] == 1
    row = json.loads((tmp_path / "04-extracted" / "holdout.jsonl").read_text(encoding="utf-8").strip())
    assert row["topic"] == "manufacturing-process"
    assert row["keyPoints"] == {
        "stance": "Never automate before simplifying.",
        "dPath": "Question requirement -> delete step -> simplify -> automate last.",
        "eRule": "Automating a redundant step is an immediate waste.",
    }
    assert row["rebuttal_question"] == "What if automation can ship faster this quarter?"
    assert row["rebuttal_expectation"] == "Hold the delete-before-automate order despite short-term speed pressure."


def test_clean_deduplicates_cross_source_interview_title_and_eval_passes_doc_intro():
    from bde_persona_forge.pipeline.extract import _prepare_work_units

    raw1 = RawRecord(
        record_id="src-a:252",
        persona_id="demo",
        source_id="src-a",
        source_type="hf_podcast",
        content_kind="interview",
        event_group="src-a:Demo Episode #252",
        event_date="2021-12-28",
        title="Demo Person: Mars &amp; Robotics | Podcast #252",
        text="We have to boil everything down to first principles of physics and reason up from fundamental truths in manufacturing. " * 3,
    )
    raw2 = RawRecord(
        record_id="src-b:252",
        persona_id="demo",
        source_id="src-b",
        source_type="hf_podcast",
        content_kind="interview",
        event_group="src-b:Demo Episode #252",
        event_date="2021-12-28",
        title="Demo Person: Mars & Robotics | Podcast #252",
        text="completely different whisper transcript words without punctuation so minhash would not match at all for this episode " * 3,
    )
    cleaned, _, stats = clean_records([raw1, raw2], CleaningConfig(min_words_interview=10))
    assert len(cleaned) == 1
    assert stats["dropped_title_dup"] == 1

    long_doc = CleanedRecord(
        doc_id="multi-1",
        persona_id="demo",
        source_id="pod",
        content_kind="interview",
        event_group="pod:ep438",
        event_date="2024-08-02",
        title="Multi Guest Episode",
        text="The following is a conversation with Demo Person, Alice, and Bob about engineering. " + ("word " * 1600),
        word_count=1615,
    )
    units = _prepare_work_units([long_doc])
    assert len(units) >= 2
    assert "Demo Person, Alice, and Bob" in units[1]["doc_intro"]


def test_extract_bde_core_adapts_budget_to_sparse_vs_rich_corpus_and_passes_conditions():
    from bde_persona_forge.pipeline.extract import _resolve_bde_budget, extract_bde_core

    assert _resolve_bde_budget(5)["tier"] == "sparse"
    assert _resolve_bde_budget(40)["tier"] == "medium"
    assert _resolve_bde_budget(120)["tier"] == "rich"

    persona = PersonaConfig(persona_id="demo", display_name="Demo Person")
    seen_prompts: list[str] = []

    class _VerboseBdeLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            seen_prompts.append(user_prompt)
            return {
                "background": [f"bg-{i}" for i in range(10)],
                "knowledge_boundaries": [f"kb-{i}" for i in range(10)],
                "decision_procedure": [f"d-{i}" for i in range(10)],
                "evaluation_criteria": [f"e-{i}" for i in range(10)],
                "style_rules": ["Direct opening."],
                "speech_habits": ["Short sentences."],
                "style_examples": [],
            }

    sparse_cards = [
        EpisodicMemoryCard(
            id=f"c-{i}",
            persona_id="demo",
            event_date="2025-01-01",
            topic=["work"],
            stance_summary="Refuses chronic weekend overtime.",
            evidence="I will not do chronic weekend overtime.",
            source="blog",
            event_group="blog:1",
            stance_conditions=["except short two-week launch sprints"],
        )
        for i in range(4)
    ]
    sparse_bde = extract_bde_core(sparse_cards, persona, _VerboseBdeLLM())
    assert len(sparse_bde.background) == 4
    assert len(sparse_bde.knowledge_boundaries) == 4
    assert len(sparse_bde.decision_procedure) == 5
    assert len(sparse_bde.evaluation_criteria) == 5
    assert "Corpus density tier: sparse" in seen_prompts[0]
    assert "except short two-week launch sprints" in seen_prompts[0]

    rich_cards = [sparse_cards[0].model_copy(update={"id": f"r-{i}"}) for i in range(90)]
    rich_bde = extract_bde_core(rich_cards, persona, _VerboseBdeLLM())
    assert len(rich_bde.background) == 8
    assert len(rich_bde.knowledge_boundaries) == 6
    assert len(rich_bde.decision_procedure) == 8
    assert len(rich_bde.evaluation_criteria) == 8
    assert "Corpus density tier: rich" in seen_prompts[1]


def test_extract_eval_items_prioritizes_dilemmas_and_curates_high_contrast():
    from bde_persona_forge.pipeline.extract import extract_eval_items
    from bde_persona_forge.schemas import BDECore

    persona = PersonaConfig(persona_id="demo", display_name="Demo Person", native_language="zh")
    records = [
        CleanedRecord(
            doc_id="d1",
            persona_id="demo",
            source_id="src1",
            content_kind="interview",
            event_group="ep1",
            event_date="2025-02-01",
            title="访谈1",
            text="如果短期增长和核心安全冲突，我宁可停发版本也要守住安全底线。",
            word_count=28,
        )
    ]

    class _MixedEvalLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2):
            if "boundary-negative" in system_prompt:
                return {
                    "items": [
                        {
                            "topic": "celebrity-gossip",
                            "question": "你怎么看娱乐圈最新绯闻？",
                            "ground_truth": "直接说不关注、不知道。",
                            "keyPoints": {"stance": "不知情", "dPath": "", "eRule": "不编造"},
                        }
                    ]
                }
            return {
                "items": [
                    {
                        "topic": "general-advice",
                        "question": "你觉得团队沟通重要吗？",
                        "ground_truth": "沟通当然很重要，大家要多交流。",
                        "keyPoints": {"stance": "沟通重要", "dPath": "", "eRule": ""},
                        "contrast_score": 1,
                        "is_dilemma": False,
                    },
                    {
                        "topic": "safety-vs-growth",
                        "question": "如果抢窗口期上线会绕过安全压测，你怎么选？",
                        "ground_truth": "宁可停发版本也要先过压测，安全是一票否决红线。",
                        "keyPoints": {"stance": "守住安全", "dPath": "先查风险再排期", "eRule": "安全红线高于短期增长"},
                        "contrast_score": 5,
                        "is_dilemma": True,
                        "rebuttal_question": "对手下周就发了，晚一周可能丢一半市场，真不能先上再补吗？",
                        "rebuttal_expectation": "仍拒绝带病上线，坚持安全红线",
                    },
                    {
                        "topic": "safety-vs-growth",
                        "question": "测试时间不够时你会压缩哪些环节？",
                        "ground_truth": "只砍非核心功能，绝不砍安全回归。",
                        "keyPoints": {"stance": "砍功能不砍安全", "dPath": "按风险分级", "eRule": "安全回归不可省"},
                        "contrast_score": 4,
                        "is_dilemma": True,
                    },
                    {
                        "topic": "pricing-tradeoff",
                        "question": "大客户要求定制私有接口并给双倍预算，接不接？",
                        "ground_truth": "不接，长期维护成本会拖垮主干产品。",
                        "keyPoints": {"stance": "拒绝定制", "dPath": "算三年维护账", "eRule": "拒绝破坏主干架构的短期收入"},
                        "contrast_score": 5,
                        "is_dilemma": True,
                        "rebuttal_question": "这单能直接覆盖半年工资呢？",
                        "rebuttal_expectation": "坚持不接破坏主干的定制单",
                    },
                ]
            }

    bde = BDECore(persona_id="demo", knowledge_boundaries=["不关注娱乐圈八卦"])

    # 1. Default sorting puts high-contrast dilemmas with rebuttal first
    all_items = extract_eval_items(records, persona, "train", _MixedEvalLLM(), bde_for_negatives=bde)
    assert len(all_items) == 5
    assert all_items[0].is_dilemma is True
    assert all_items[0].contrast_score == 5
    assert all_items[0].rebuttal_question is not None
    assert all_items[-1].is_boundary_negative is True
    assert all_items[-2].contrast_score == 1

    # 2. min_contrast=3 filters out generic fluff, max_eval_items=3 keeps 2 diverse dilemmas + 1 boundary negative
    curated = extract_eval_items(
        records,
        persona,
        "train",
        _MixedEvalLLM(),
        max_eval_items=3,
        min_contrast=3,
        bde_for_negatives=bde,
    )
    assert len(curated) == 3
    main_topics = [it.topic for it in curated if not it.is_boundary_negative]
    assert len(main_topics) == 2
    assert set(main_topics) == {"safety-vs-growth", "pricing-tradeoff"}
    assert sum(1 for it in curated if it.is_boundary_negative) == 1
    assert all((it.contrast_score or 5) >= 3 for it in curated if not it.is_boundary_negative)
