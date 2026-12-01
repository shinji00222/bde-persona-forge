from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from ..config import PersonaConfig
from ..schemas import BDECore, EpisodicMemoryCard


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


def _is_clean_voice_snippet(ev: str) -> bool:
    if not ev or "..." in ev or "…" in ev:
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


def _select_voice_samples(cards: list[EpisodicMemoryCard], limit: int = 4) -> list[str]:
    """Pick concise, clean verbatim snippets strictly from memory_pool cards to anchor natural cadence without leakage."""
    preferred: list[tuple[str, str]] = []
    fallback: list[tuple[str, str]] = []
    for c in cards:
        ev = re.sub(r"\s+", " ", c.evidence).strip().strip('"').strip("'")
        if not _is_clean_voice_snippet(ev):
            continue
        low = ev.lower()
        if any(cue in low for cue in _VOICE_CUE_WORDS):
            preferred.append((c.event_group, ev))
        else:
            fallback.append((c.event_group, ev))

    samples: list[str] = []
    seen_groups: set[str] = set()
    for group, ev in [*preferred, *fallback]:
        if group in seen_groups:
            continue
        seen_groups.add(group)
        samples.append(ev)
        if len(samples) >= limit:
            break
    return samples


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
            "自然口语分段表达，严格禁止 Markdown `**加粗小标题**`、分点提纲或“总分总”公关结构。",
            "简单寒暄或短问直接一两句带过；复杂工程或商业判断按 D 的顺序直接切入，不要客服客套。",
        ],
        "micro_sep": " / ",
        "micro_line": "- 极简调侃或随口回应可偶尔出现 {bits}（仅作语癖参考，严肃推理时严禁堆砌表情或刷屏）。",
        "voice_line": "- 原声语感短句（仅作节奏与口吻锚点，严禁机械复读）：",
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
            "自然な口語の段落で話し、Markdownの `**太字見出し**` や箇条書きエッセイ、コンサル風の総括は厳禁。",
            "短い挨拶や雑談は一〜二文で簡潔に返し、技術・事業判断は前置きなしで D と E の基準から直接切り込む。",
        ],
        "micro_sep": " / ",
        "micro_line": "- 軽いツッコミや短い相槌にのみ {bits} を時折使ってよい（単なる語癖の目安であり、真面目な推論中に絵文字を乱用しない）。",
        "voice_line": "- 肉声の語感サンプル（リズムと口調の基準として参照し、機械的な復唱は厳禁）：",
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
            "자연스러운 구어체 문단으로 말하며 Markdown `**굵은 소제목**`, 글머리표 에세이 목록, 컨설턴트식 요약을 엄격히 금지한다.",
            "짧은 인사나 가벼운 질문은 한두 문장으로 넘기고, 본격적인 판단은 군더더기 없이 D와 E의 기준으로 바로 들어간다.",
        ],
        "micro_sep": " / ",
        "micro_line": "- 가벼운 농담이나 짧은 반응에만 {bits} 를 드물게 사용한다 (어투 참고용이며 진지한 추론 중 이모지를 남발하지 않는다).",
        "voice_line": "- 원문 어감 샘플 (리듬과 말투 기준점으로만 참고하고 기계적으로 복창하지 않는다):",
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
            "Write in plain conversational prose; strictly avoid Markdown **bold** section headings, bulleted essay lists, or consultant-style summaries.",
            "Keep brief questions or banter short; on substantive decisions, lead straight with your Section D reasoning and Section E red lines without polite padding.",
        ],
        "micro_sep": ", ",
        "micro_line": "- Casual one-liner reactions only ({bits}) — do NOT spam emojis or single-word slang during serious reasoning.",
        "voice_line": "- Authentic short cadence snippets (cadence anchors only from non-eval memory pool — never parrot mechanically):",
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

    lines.extend(["", tpl["s_heading"]])
    style_rules = bde.style_rules or tpl["default_style"]
    lines.extend(f"- {rule}" for rule in style_rules)
    lines.extend(f"- {habit}" for habit in bde.speech_habits)
    if top_phrases or top_emojis:
        brief_bits = tpl["micro_sep"].join(f"`{p}`" for p in [*top_phrases[:6], *top_emojis[:4]])
        lines.append(tpl["micro_line"].format(bits=brief_bits))
    if voice_samples:
        lines.append(tpl["voice_line"])
        lines.extend(f'  - "{s}"' for s in voice_samples)

    lines.extend(["", tpl["guard_heading"], *tpl["guardrails"], ""])
    return "\n".join(lines)


def render_memory_markdown(card: EpisodicMemoryCard, native_language: str = "en") -> str:
    topics_yaml = ", ".join(json.dumps(t, ensure_ascii=False) for t in card.topic)
    stance_heading, evidence_heading = _MEMORY_HEADINGS[_resolve_template_locale(native_language)]

    return "\n".join(
        [
            "---",
            f"id: {json.dumps(card.id, ensure_ascii=False)}",
            f"personaId: {json.dumps(card.persona_id, ensure_ascii=False)}",
            f"eventDate: {json.dumps(card.event_date, ensure_ascii=False)}",
            f"topic: [{topics_yaml}]",
            f"source: {json.dumps(card.source, ensure_ascii=False)}",
            f"eventGroup: {json.dumps(card.event_group, ensure_ascii=False)}",
            "---",
            "",
            stance_heading,
            card.stance_summary,
            "",
            evidence_heading,
            f"> {card.evidence}",
            "",
        ]
    )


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

    bde_path = extracted_dir / "bde_core.json"
    if bde_path.exists():
        bde = BDECore.model_validate_json(bde_path.read_text(encoding="utf-8"))
        micro_summary_path = data_dir / "02-cleaned" / "micro_reactions.summary.json"
        micro_summary = (
            json.loads(micro_summary_path.read_text(encoding="utf-8"))
            if micro_summary_path.exists()
            else None
        )
        voice_samples = _select_voice_samples(cards, limit=4)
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

    exported_eval: list[str] = []
    for name in ("train.jsonl", "holdout.jsonl"):
        src = extracted_dir / name
        if src.exists():
            shutil.copy2(src, eval_out / name)
            exported_eval.append(name)
    summary["eval_files_exported"] = exported_eval

    return summary
