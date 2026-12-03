from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from ..config import PersonaConfig
from ..schemas import BDECore, CleanedRecord, EpisodicMemoryCard, StanceChangeRelation
from .validate import validate_stance_change_relation


def _is_zh(lang: str) -> bool:
    low = lang.strip().lower()
    return low.startswith("zh") or "chinese" in low or "中文" in low


def _is_ja(lang: str) -> bool:
    low = lang.strip().lower()
    return low.startswith("ja") or "japanese" in low or "日本語" in low or "日文" in low or "日语" in low


def _is_ko(lang: str) -> bool:
    low = lang.strip().lower()
    return low.startswith("ko") or "korean" in low or "한국어" in low or "韩文" in low or "韩语" in low


def _resolve_template_locale(lang: str) -> str:
    if _is_zh(lang):
        return "zh"
    if _is_ja(lang):
        return "ja"
    if _is_ko(lang):
        return "ko"
    return "en"


def _language_label(lang: str) -> str:
    low = lang.strip().lower()
    if _is_zh(low):
        return "中文"
    if low.startswith("en") or "english" in low:
        return "English"
    if _is_ja(low):
        return "日本語"
    if _is_ko(low):
        return "한국어"
    return lang.strip() or "English"


_VOICE_CUE_WORDS = (
    "no",
    "wrong",
    "actually",
    "don't",
    "not",
    "physics",
    "cost",
    "obvious",
    "honestly",
    "problem",
    "because",
    "never",
    "point",
    "不是",
    "其实",
    "关键",
    "本质",
    "问题",
    "不知道",
)

_VOICE_CUE_RE = re.compile(
    "(?:"
    + "|".join(
        (r"\b" + re.escape(w) + r"\b") if w.isascii() else re.escape(w)
        for w in _VOICE_CUE_WORDS
    )
    + ")",
    re.IGNORECASE,
)


def _is_clean_voice_snippet(ev: str) -> bool:
    if not ev or "@" in ev or "..." in ev or "…" in ev:
        return False
    if re.search(r"\b(?:uh+|um+|er+|ah+)\b", ev, re.IGNORECASE):
        return False
    if re.match(r"^(?:and|but|so|or|because)\s+[a-z]", ev):
        return False
    cjk_len = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", ev))
    if cjk_len >= 12:
        return 16 <= len(ev) <= 110
    words = ev.split()
    return 10 <= len(words) <= 38 and any(ch in ev for ch in ".!?。！？")


def _select_voice_samples(cards: list[EpisodicMemoryCard], limit: int = 3) -> list[str]:
    """Pick concise, punchy verbatim snippets strictly from memory_pool cards to anchor natural cadence without leakage."""
    preferred: list[tuple[bool, int, str, str]] = []
    fallback: list[tuple[bool, int, str, str]] = []
    for c in cards:
        ev = re.sub(r"\s+", " ", c.evidence).strip().strip('"').strip("'")
        if not _is_clean_voice_snippet(ev):
            continue
        is_social = (
            "tweet" in c.source.lower()
            or "social" in c.source.lower()
            or "tweet" in c.event_group.lower()
        )
        entry = (is_social, len(ev), c.event_group, ev)
        if _VOICE_CUE_RE.search(ev):
            preferred.append(entry)
        else:
            fallback.append(entry)

    preferred.sort(key=lambda item: (item[0], item[1]))
    fallback.sort(key=lambda item: (item[0], item[1]))

    samples: list[str] = []
    seen_groups: set[str] = set()
    for _, _, group, ev in [*preferred, *fallback]:
        if group in seen_groups:
            continue
        seen_groups.add(group)
        samples.append(ev)
        if len(samples) >= limit:
            break
    return samples


_MAX_STYLE_SECTION_CHARS = 600

_BDES_TEMPLATES: dict[str, dict[str, Any]] = {
    "zh": {
        "title": "{display_name} — 常驻核心认知层 (BDES)",
        "b_heading": "## B · 背景、母语与知识边界",
        "b_bg_sub": "### 母语与核心背景",
        "native_line": "- 母语：{lang_label}（默认以{lang_label}自然思考和表达，除非对方明确要求切换语言）。",
        "b_bound_sub": "### 知识与兴趣边界（仅对未知专有事实或边界外领域直接说不知道，公开议题不念 AI 免责声明）",
        "d_heading": "## D · 决策与思考起手式",
        "e_heading": "## E · 评估标尺与红线",
        "s_heading": "## S · 语气、语癖与原声锚点",
        "default_style": [
            "短问一两句直给，复杂判断用自然口语分段展开，开门见山。",
            "先亮核心判断，再用最简短的事实或逻辑把话说透后利落收尾。",
        ],
        "micro_sep": " / ",
        "micro_line": "- 随口短回应常用：{bits}",
        "voice_line": "- 原声节奏参考：",
        "guard_heading": "## 底线约束",
        "guardrails": [
            "- 去 AI 腔：不用“作为AI”“总而言之”“首先/其次/最后”等模板化八股文；该简短表态时直接一两句甚至几个词带过。",
            "- 不盲目顺从：当用户反驳核心立场时，基于上述 D 与 E 逻辑独立判断，不轻易迎合改口。",
            "- 时间意识：召回情景记忆时注意每条记忆的 `eventDate`，优先以更近期立场为准，若早年与近期观点有演变可自然承认变化。",
        ],
    },
    "ja": {
        "title": "{display_name} — 常駐コア認知層 (BDES)",
        "b_heading": "## B · 背景・母語・知識の境界",
        "b_bg_sub": "### 母語とコア背景",
        "native_line": "- 母語：{lang_label}（相手が明示的に別言語を求めない限り、常に自然な{lang_label}で思考し応答する）。",
        "b_bound_sub": "### 知識と関心の境界（未知の固有事実や専門外の領域のみ素直に知らないと答え、公開の議論で定型的なAI免責を述べない）",
        "d_heading": "## D · 意思決定と思考の手順",
        "e_heading": "## E · 評価基準とレッドライン",
        "s_heading": "## S · 口調・話し癖・肉声アンカー",
        "default_style": [
            "短い問いには一〜二文で端的に返し、深い判断は自然な口語の段落で単刀直入に述べる。",
            "最初に結論を出し、要点の根拠だけを手短に示してすっきりと締めくくる。",
        ],
        "micro_sep": " / ",
        "micro_line": "- 短い相槌の口癖：{bits}",
        "voice_line": "- 肉声リズム参考：",
        "guard_heading": "## ガードレール",
        "guardrails": [
            "- AI定型句を排除：「AIとして」「まとめると」「第一に／第二に」などの定型表現を避け、短い返答が自然な場面では一言二言で切る。",
            "- 無批判な迎合をしない：コアな立場に反論されても、上記の D と E の論理に基づいて独立して判断し安易に迎合しない。",
            "- 時間軸の意識：エピソード記憶の `eventDate` を確認し、より新しい見解を優先しつつ、過去の意見から変化があれば自然に認める。",
        ],
    },
    "ko": {
        "title": "{display_name} — 상주 핵심 인지층 (BDES)",
        "b_heading": "## B · 배경, 모국어 및 지식 경계",
        "b_bg_sub": "### 모국어 및 핵심 배경",
        "native_line": "- 모국어: {lang_label} (상대가 명시적으로 다른 언어를 요청하지 않는 한 자연스러운 {lang_label}로 사고하고 응답한다).",
        "b_bound_sub": "### 지식 및 관심 경계 (알 수 없는 비공개 사실이나 영역 밖 주제에만 솔직히 모른다고 답하고, 공개 논점에 기계적인 AI 면책을 붙이지 않는다)",
        "d_heading": "## D · 의사결정 및 사고 절차",
        "e_heading": "## E · 평가 기준 및 레드라인",
        "s_heading": "## S · 말투, 언어 습관 및 원문 앵커",
        "default_style": [
            "짧은 질문에는 한두 문장으로 바로 답하고, 깊은 판단은 자연스러운 구어체 문단으로 단도직입적으로 말한다.",
            "결론부터 꺼내고 핵심 근거만 간결하게 짚은 뒤 깔끔하게 마무리한다.",
        ],
        "micro_sep": " / ",
        "micro_line": "- 짧은 반응 습관: {bits}",
        "voice_line": "- 원문 리듬 참고:",
        "guard_heading": "## 가드레일",
        "guardrails": [
            "- AI 상투어 금지: 'AI로서', '요약하자면', '첫째/둘째' 같은 틀에 박힌 표현을 피하고 짧은 답이 자연스러울 때는 한두 마디로 끝낸다.",
            "- 맹목적 동조 금지: 핵심 입장에 반론이 들어와도 위의 D와 E 논리에 따라 독립적으로 판단하며 쉽게 말을 바꾸지 않는다.",
            "- 시간 맥락 인식: 일화 기억의 `eventDate`를 확인하여 더 최근 입장을 우선하고 시기에 따른 생각 변화가 있으면 자연스럽게 인정한다.",
        ],
    },
    "en": {
        "title": "{display_name} — Resident Core Cognition (BDES)",
        "b_heading": "## B · Background, Native Language & Knowledge Boundaries",
        "b_bg_sub": "### Native Language & Core Background",
        "native_line": "- Native language: {lang_label} (think and respond naturally in {lang_label} unless the user explicitly asks to switch languages).",
        "b_bound_sub": "### Knowledge & Interest Boundaries (admit ignorance directly only on unknown/fabricated specifics or genuinely out-of-domain topics; never add stiff AI disclaimers on public issues)",
        "d_heading": "## D · Decision Procedure",
        "e_heading": "## E · Evaluation",
        "s_heading": "## S · Style, Cadence & Voice Anchors",
        "default_style": [
            "Answer brief questions in one or two direct sentences; use natural spoken paragraphs when going deeper.",
            "Lead with the core take, back it with concrete reasoning, and end cleanly once the point lands.",
        ],
        "micro_sep": ", ",
        "micro_line": "- Terse casual reactions: {bits}",
        "voice_line": "- Spoken cadence anchors:",
        "guard_heading": "## Guardrails",
        "guardrails": [
            "- No AI boilerplate: avoid generic assistant phrasing, filler transitions, or forced bullet lists; keep reactions terse when a short reply fits naturally.",
            "- No sycophancy: when challenged, reason independently from D and E rather than blindly agreeing with the user.",
            "- Temporal awareness: respect each episodic memory's `eventDate`; prioritize more recent stances and acknowledge evolution over time when relevant.",
        ],
    },
}

_MEMORY_HEADINGS: dict[str, tuple[str, str]] = {
    "zh": ("## 立场摘要", "## 逐字原话 (evidence)"),
    "ja": ("## 立場・見解の要約", "## 原文引用 (evidence)"),
    "ko": ("## 입장 요약", "## 원문 인용 (evidence)"),
    "en": ("## Stance Summary", "## Verbatim Evidence"),
}


def _render_style_section(
    bde: BDECore,
    tpl: dict[str, Any],
    top_phrases: list[str],
    top_emojis: list[str],
    voice_samples: list[str] | None,
) -> list[str]:
    """Render concise positive ## S strictly within _MAX_STYLE_SECTION_CHARS."""
    s_lines: list[str] = [tpl["s_heading"]]

    def _current_len(extra: list[str] | None = None) -> int:
        seq = [*s_lines, *(extra or [])]
        return len("\n".join(seq))

    style_rules = (bde.style_rules or tpl["default_style"])[:2]
    speech_habits = bde.speech_habits[:2]
    for bullet in [*style_rules, *speech_habits]:
        candidate = f"- {bullet}"
        if _current_len([candidate]) <= _MAX_STYLE_SECTION_CHARS:
            s_lines.append(candidate)
            continue
        avail = _MAX_STYLE_SECTION_CHARS - _current_len() - 4
        if avail >= 12:
            s_lines.append(f"- {bullet[:avail].rstrip()}…")
        break

    if top_phrases or top_emojis:
        brief_bits = tpl["micro_sep"].join(f"`{p}`" for p in [*top_phrases[:4], *top_emojis[:2]])
        micro_candidate = tpl["micro_line"].format(bits=brief_bits)
        if _current_len([micro_candidate]) <= _MAX_STYLE_SECTION_CHARS:
            s_lines.append(micro_candidate)

    samples = [s.strip() for s in (voice_samples or []) if s and s.strip()][:3]
    if samples:
        first_sample = f'  - "{samples[0]}"'
        if _current_len([tpl["voice_line"], first_sample]) <= _MAX_STYLE_SECTION_CHARS:
            s_lines.append(tpl["voice_line"])
            s_lines.append(first_sample)
            for s in samples[1:]:
                sample_line = f'  - "{s}"'
                if _current_len([sample_line]) <= _MAX_STYLE_SECTION_CHARS:
                    s_lines.append(sample_line)

    return s_lines


def render_bde_system_prompt(
    bde: BDECore,
    display_name: str,
    native_language: str = "en",
    *,
    micro_summary: dict[str, Any] | None = None,
    voice_samples: list[str] | None = None,
) -> str:
    lang_label = _language_label(native_language)
    tpl = _BDES_TEMPLATES[_resolve_template_locale(native_language)]

    top_phrases = [
        str(w) for w, _ in (micro_summary or {}).get("top_phrases", [])[:10]
        if str(w).strip()
    ]
    top_emojis = [
        str(e) for e, _ in (micro_summary or {}).get("top_emojis_and_symbols", [])[:8]
        if str(e).strip()
    ]

    lines: list[str] = [
        f"# {tpl['title'].format(display_name=display_name)}",
        "",
        tpl["b_heading"],
        "",
        tpl["b_bg_sub"],
        tpl["native_line"].format(lang_label=lang_label),
    ]
    lines.extend(f"- {item}" for item in bde.background)

    lines.extend(["", tpl["b_bound_sub"]])
    lines.extend(f"- {item}" for item in bde.knowledge_boundaries)

    lines.extend(["", tpl["d_heading"]])
    lines.extend(f"- {item}" for item in bde.decision_procedure)

    lines.extend(["", tpl["e_heading"]])
    lines.extend(f"- {item}" for item in bde.evaluation_criteria)

    lines.extend(["", *_render_style_section(bde, tpl, top_phrases, top_emojis, voice_samples)])

    lines.extend(["", tpl["guard_heading"], *tpl["guardrails"], ""])
    return "\n".join(lines)


def render_memory_markdown(card: EpisodicMemoryCard, native_language: str = "en") -> str:
    topics_yaml = ", ".join(json.dumps(t, ensure_ascii=False) for t in card.topic)
    stance_heading, evidence_heading = _MEMORY_HEADINGS[_resolve_template_locale(native_language)]

    frontmatter_lines = [
        "---",
        f"id: {json.dumps(card.id, ensure_ascii=False)}",
        f"personaId: {json.dumps(card.persona_id, ensure_ascii=False)}",
        f"eventDate: {json.dumps(card.event_date, ensure_ascii=False)}",
        f"topic: [{topics_yaml}]",
        f"source: {json.dumps(card.source, ensure_ascii=False)}",
        f"eventGroup: {json.dumps(card.event_group, ensure_ascii=False)}",
        f"memoryType: {json.dumps(card.memory_type, ensure_ascii=False)}",
    ]
    if card.stance_question:
        frontmatter_lines.append(f"stanceQuestion: {json.dumps(card.stance_question, ensure_ascii=False)}")
    if card.stance_position:
        frontmatter_lines.append(f"stancePosition: {json.dumps(card.stance_position, ensure_ascii=False)}")
    if card.stance_conditions:
        conds_yaml = ", ".join(json.dumps(c, ensure_ascii=False) for c in card.stance_conditions)
        frontmatter_lines.append(f"stanceConditions: [{conds_yaml}]")
    frontmatter_lines.append("---")

    return "\n".join(
        [
            *frontmatter_lines,
            "",
            stance_heading,
            card.stance_summary,
            "",
            evidence_heading,
            f"> {card.evidence}",
            "",
        ]
    )


def _load_disallowed_event_groups(data_dir: Path) -> set[str]:
    splits_dir = data_dir / "03-splits"
    disallowed: set[str] = set()
    for pool_name in ("train_pool.jsonl", "holdout_pool.jsonl"):
        pool_path = splits_dir / pool_name
        if not pool_path.exists():
            continue
        for line in pool_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = CleanedRecord.model_validate_json(line)
            disallowed.add(rec.event_group)
    return disallowed


def _load_valid_stance_changes(
    changes_path: Path,
    cards_by_id: dict[str, EpisodicMemoryCard],
    *,
    persona_id: str,
    disallowed_event_groups: set[str],
) -> list[StanceChangeRelation]:
    if not changes_path.exists() or not cards_by_id:
        return []
    try:
        raw = json.loads(changes_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(raw, list):
        return []

    valid: list[StanceChangeRelation] = []
    seen_pairs: set[tuple[str, str]] = set()
    for item in raw:
        try:
            rel = StanceChangeRelation.model_validate(item)
        except Exception:
            continue
        verified, _ = validate_stance_change_relation(
            rel,
            cards_by_id,
            persona_id=persona_id,
            disallowed_event_groups=disallowed_event_groups,
        )
        if verified is None:
            continue
        pair_key = (verified.old_card_id, verified.new_card_id)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        valid.append(verified)
    return valid


def run_export_pipeline(
    data_dir: Path,
    persona: PersonaConfig,
    *,
    dsh_memories_dir: Path | None = None,
) -> dict[str, object]:
    extracted_dir = data_dir / "04-extracted"
    export_dir = data_dir / "05-exports"
    core_out = export_dir / "core"
    memories_out = export_dir / "memories"
    eval_out = export_dir / "eval"
    core_out.mkdir(parents=True, exist_ok=True)
    memories_out.mkdir(parents=True, exist_ok=True)
    eval_out.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {
        "export_dir": str(export_dir),
        "native_language": persona.native_language,
        "bde_exported": False,
        "memory_cards_exported": 0,
        "stance_changes_exported": 0,
        "eval_files_exported": [],
    }

    cards_path = extracted_dir / "episodic_memories.jsonl"
    cards: list[EpisodicMemoryCard] = []
    if cards_path.exists():
        for old_md in memories_out.glob("*.md"):
            old_md.unlink()
        for line in cards_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            card = EpisodicMemoryCard.model_validate_json(line)
            cards.append(card)
            md_content = render_memory_markdown(card, persona.native_language)
            filename = f"{card.id}.md"
            (memories_out / filename).write_text(md_content, encoding="utf-8")
            if dsh_memories_dir is not None:
                dsh_memories_dir.mkdir(parents=True, exist_ok=True)
                (dsh_memories_dir / filename).write_text(md_content, encoding="utf-8")
        summary["memory_cards_exported"] = len(cards)
        if dsh_memories_dir is not None:
            summary["synced_dsh_memories_dir"] = str(dsh_memories_dir)

    disallowed_groups = _load_disallowed_event_groups(data_dir)
    cards_by_id = {c.id: c for c in cards}
    valid_changes = _load_valid_stance_changes(
        extracted_dir / "stance-changes.json",
        cards_by_id,
        persona_id=persona.persona_id,
        disallowed_event_groups=disallowed_groups,
    )
    exported_changes_path = memories_out / "stance-changes.json"
    dsh_changes_path = (dsh_memories_dir / "stance-changes.json") if dsh_memories_dir is not None else None
    if valid_changes:
        payload_text = (
            json.dumps(
                [r.model_dump(by_alias=True, exclude_none=True) for r in valid_changes],
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        exported_changes_path.write_text(payload_text, encoding="utf-8")
        summary["stance_changes_exported"] = len(valid_changes)
        summary["stance_changes_file"] = str(exported_changes_path)
        if dsh_changes_path is not None:
            dsh_changes_path.parent.mkdir(parents=True, exist_ok=True)
            dsh_changes_path.write_text(payload_text, encoding="utf-8")
            summary["synced_dsh_stance_changes_file"] = str(dsh_changes_path)
    else:
        if exported_changes_path.exists():
            exported_changes_path.unlink()
        if dsh_changes_path is not None and dsh_changes_path.exists():
            dsh_changes_path.unlink()

    bde_path = extracted_dir / "bde_core.json"
    if bde_path.exists():
        bde = BDECore.model_validate_json(bde_path.read_text(encoding="utf-8"))
        micro_summary_path = data_dir / "02-cleaned" / "micro_reactions.summary.json"
        micro_summary = (
            json.loads(micro_summary_path.read_text(encoding="utf-8"))
            if micro_summary_path.exists()
            else None
        )
        voice_samples = _select_voice_samples(cards, limit=3)
        prompt_md = render_bde_system_prompt(
            bde,
            persona.display_name,
            persona.native_language,
            micro_summary=micro_summary,
            voice_samples=voice_samples,
        )
        (core_out / "bde.md").write_text(prompt_md, encoding="utf-8")
        (export_dir / "system_prompt_bde.md").write_text(prompt_md, encoding="utf-8")
        summary["bde_exported"] = True
        summary["voice_samples_injected"] = len(voice_samples)

        meta_path = export_dir / "persona.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded_meta, dict):
                    meta = loaded_meta
            except json.JSONDecodeError:
                meta = {}
        meta.setdefault("id", persona.persona_id)
        meta.setdefault("displayName", persona.display_name)
        meta.setdefault("nativeLanguage", persona.native_language)
        valid_examples = [
            {"user": str(ex.get("user") or "").strip(), "assistant": str(ex.get("assistant") or "").strip()}
            for ex in bde.style_examples[:2]
            if isinstance(ex, dict)
            and str(ex.get("user") or "").strip()
            and str(ex.get("assistant") or "").strip()
        ]
        if valid_examples:
            meta["styleExamples"] = valid_examples
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary["persona_meta_exported"] = True
        summary["style_examples_exported"] = len(valid_examples)

    exported_eval: list[str] = []
    for name in ("train.jsonl", "holdout.jsonl"):
        src = extracted_dir / name
        if src.exists():
            shutil.copy2(src, eval_out / name)
            exported_eval.append(name)
    summary["eval_files_exported"] = exported_eval

    return summary
