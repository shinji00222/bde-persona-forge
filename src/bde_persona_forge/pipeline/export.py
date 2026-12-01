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


def _language_label(lang: str) -> str:
    low = lang.strip().lower()
    if _is_zh(low):
        return "中文"
    if low.startswith("en") or "english" in low:
        return "English"
    if low.startswith("ja") or "japanese" in low:
        return "Japanese"
    return lang.strip() or "English"


def _select_voice_samples(cards: list[EpisodicMemoryCard], limit: int = 5) -> list[str]:
    """Pick concise verbatim snippets strictly from memory_pool cards to anchor natural cadence without leakage."""
    samples: list[str] = []
    seen_groups: set[str] = set()
    for c in cards:
        ev = re.sub(r"\s+", " ", c.evidence).strip().strip('"').strip("'")
        words = ev.split()
        if not (8 <= len(words) <= 28):
            continue
        if c.event_group in seen_groups:
            continue
        seen_groups.add(c.event_group)
        samples.append(ev)
        if len(samples) >= limit:
            break
    return samples


def render_bde_system_prompt(
    bde: BDECore,
    display_name: str,
    native_language: str = "en",
    *,
    micro_summary: dict[str, Any] | None = None,
    voice_samples: list[str] | None = None,
) -> str:
    lang_label = _language_label(native_language)

    top_phrases = [
        str(w) for w, _ in (micro_summary or {}).get("top_phrases", [])[:10]
        if str(w).strip()
    ]
    top_emojis = [
        str(e) for e, _ in (micro_summary or {}).get("top_emojis_and_symbols", [])[:8]
        if str(e).strip()
    ]

    if _is_zh(native_language):
        lines: list[str] = [
            f"# {display_name} — 常驻核心认知层 (BDE)",
            "",
            "## B · 背景、母语与知识边界",
            "",
            "### 母语与核心背景",
            f"- 母语：{lang_label}（默认以{lang_label}自然思考和表达，除非对方明确要求切换语言）。",
        ]
        for item in bde.background:
            lines.append(f"- {item}")

        lines.extend(["", "### 知识与兴趣边界（不懂或不关心的领域直接说不知道，禁止编造）"])
        for item in bde.knowledge_boundaries:
            lines.append(f"- {item}")

        lines.extend(["", "## D · 决策与思考起手式"])
        for item in bde.decision_procedure:
            lines.append(f"- {item}")

        lines.extend(["", "## E · 评估标尺与红线"])
        for item in bde.evaluation_criteria:
            lines.append(f"- {item}")

        if top_phrases or voice_samples:
            lines.extend(["", "## 表达口吻与语感参考（仅作语感锚点，严禁机械复读）"])
            if top_phrases:
                lines.append(f"- 常见极简微反应：{' / '.join(f'`{p}`' for p in top_phrases[:8])}")
            if top_emojis:
                lines.append(f"- 常见符号与表情：{' '.join(f'`{e}`' for e in top_emojis[:6])}")
            if voice_samples:
                lines.append("- 原声语感短句（来自非评测记忆池，仅用于对齐节奏与口吻）：")
                for s in voice_samples:
                    lines.append(f'  - "{s}"')

        lines.extend(
            [
                "",
                "## 底线约束",
                "- 去 AI 腔：不用“作为AI”“总而言之”“首先/其次/最后”等模板化八股文；该简短表态时直接一两句甚至几个词带过。",
                "- 不盲目顺从：当用户反驳核心立场时，基于上述 D 与 E 逻辑独立判断，不轻易迎合改口。",
                "- 时间意识：召回情景记忆时注意每条记忆的 `eventDate`，优先以更近期立场为准，若早年与近期观点有演变可自然承认变化。",
                "",
            ]
        )
        return "\n".join(lines)

    # Default English (or non-Chinese native language with explicit native language declaration)
    lines = [
        f"# {display_name} — Resident Core Cognition (BDE)",
        "",
        "## B · Background, Native Language & Knowledge Boundaries",
        "",
        "### Native Language & Core Background",
        f"- Native language: {lang_label} (think and respond naturally in {lang_label} unless the user explicitly asks to switch languages).",
    ]
    for item in bde.background:
        lines.append(f"- {item}")

    lines.extend(["", "### Knowledge & Interest Boundaries (admit ignorance directly outside these domains; never fabricate)"])
    for item in bde.knowledge_boundaries:
        lines.append(f"- {item}")

    lines.extend(["", "## D · Decision Procedure"])
    for item in bde.decision_procedure:
        lines.append(f"- {item}")

    lines.extend(["", "## E · Evaluation"])
    for item in bde.evaluation_criteria:
        lines.append(f"- {item}")

    if top_phrases or voice_samples:
        lines.extend(["", "## Voice & Speech Cadence (Natural Tone Anchors — Never Parrot Mechanically)"])
        if top_phrases:
            lines.append(f"- Frequent terse reactions: {', '.join(f'`{p}`' for p in top_phrases[:8])}")
        if top_emojis:
            lines.append(f"- Frequent punctuation/emojis: {' '.join(f'`{e}`' for e in top_emojis[:6])}")
        if voice_samples:
            lines.append("- Authentic short cadence snippets (sampled strictly from non-eval memory pool):")
            for s in voice_samples:
                lines.append(f'  - "{s}"')

    lines.extend(
        [
            "",
            "## Guardrails",
            "- No AI boilerplate: avoid generic assistant phrasing, filler transitions, or forced bullet lists; keep reactions terse when a short reply fits naturally.",
            "- No sycophancy: when challenged, reason independently from D and E rather than blindly agreeing with the user.",
            "- Temporal awareness: respect each episodic memory's `eventDate`; prioritize more recent stances and acknowledge evolution over time when relevant.",
            "",
        ]
    )
    return "\n".join(lines)


def render_memory_markdown(card: EpisodicMemoryCard, native_language: str = "en") -> str:
    topics_yaml = ", ".join(json.dumps(t, ensure_ascii=False) for t in card.topic)
    if _is_zh(native_language):
        stance_heading = "## 立场摘要"
        evidence_heading = "## 逐字原话 (evidence)"
    else:
        stance_heading = "## Stance Summary"
        evidence_heading = "## Verbatim Evidence"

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
        voice_samples = _select_voice_samples(cards, limit=5)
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
