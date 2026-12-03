from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal, Protocol

from ..config import PersonaConfig
from ..schemas import (
    BDECore,
    CleanedRecord,
    EpisodicMemoryCard,
    EvalItem,
    EvalKeyPoints,
    StanceChangeRelation,
)
from .validate import (
    is_strictly_earlier_date,
    parse_event_date_bounds,
    validate_stance_change_relation,
    verify_verbatim_evidence,
)


class JsonLLM(Protocol):
    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
    ) -> dict[str, Any]: ...


def chunk_text(text: str, max_chars: int = 6000, overlap: int = 400) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            cut = text.rfind("\n", start + max_chars // 2, end)
            if cut == -1:
                cut = text.rfind(". ", start + max_chars // 2, end)
            if cut == -1:
                for delim in ("。", "！", "？"):
                    cjk_cut = text.rfind(delim, start + max_chars // 2, end)
                    if cjk_cut > cut:
                        cut = cjk_cut
            if cut != -1:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _prepare_work_units(
    records: list[CleanedRecord],
    *,
    require_date: bool = False,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    social_batch_chars: int = 5000,
) -> list[dict[str, Any]]:
    """
    Convert records into LLM work units:
    - Long-form interviews/earnings/docs are chunked individually.
    - Short social posts sharing the same event_group are packed into ~5000-char batches
      to cut API calls and token overhead by ~20x while keeping per-post dates intact.
    """
    filtered = [r for r in records if (r.event_date if require_date else True)]
    order_map = {id(r): idx for idx, r in enumerate(filtered)}
    long_form = sorted(
        [r for r in filtered if r.content_kind != "social"],
        key=lambda r: -r.word_count,
    )
    socials = [r for r in filtered if r.content_kind == "social"]

    if max_docs is not None:
        combined = long_form + socials
        combined = combined[:max_docs]
        long_form = [r for r in combined if r.content_kind != "social"]
        socials = [r for r in combined if r.content_kind == "social"]

    units: list[dict[str, Any]] = []
    # Group short interview/document turns sharing the same event_group into ~4500-char batches
    # (cuts LLM API calls by ~5-10x while keeping target verbatim text strictly separate from context).
    long_by_group: dict[str, list[CleanedRecord]] = defaultdict(list)
    solo_long: list[CleanedRecord] = []
    for rec in long_form:
        if len(rec.text) < 2000:
            long_by_group[rec.event_group].append(rec)
        else:
            solo_long.append(rec)
    for gid, grecs in long_by_group.items():
        if len(grecs) == 1:
            solo_long.append(grecs[0])
            continue
        grecs.sort(key=lambda r: order_map.get(id(r), 0))
        buf_text: list[str] = []
        buf_ctx: list[str] = []
        buf_len = 0
        batch_idx = 0
        latest_date = "unknown"
        for rec in grecs:
            d = rec.event_date or "unknown"
            if d != "unknown":
                latest_date = d
            entry = rec.text
            if buf_text and buf_len + len(entry) > 4500:
                units.append(
                    {
                        "unit_id": f"{gid}:lb{batch_idx}",
                        "source": grecs[0].title or grecs[0].source_id,
                        "event_group": gid,
                        "event_date": latest_date,
                        "doc_intro": "",
                        "context_notes": "\n".join(buf_ctx),
                        "text": "\n\n".join(buf_text),
                    }
                )
                buf_text = []
                buf_ctx = []
                buf_len = 0
                batch_idx += 1
            if rec.context:
                buf_ctx.append(f"- {rec.context[:240]}")
            buf_text.append(entry)
            buf_len += len(entry) + 2
        if buf_text:
            units.append(
                {
                    "unit_id": f"{gid}:lb{batch_idx}",
                    "source": grecs[0].title or grecs[0].source_id,
                    "event_group": gid,
                    "event_date": latest_date,
                    "doc_intro": "",
                    "context_notes": "\n".join(buf_ctx),
                    "text": "\n\n".join(buf_text),
                }
            )

    for rec in solo_long:
        chunks = chunk_text(rec.text)
        doc_intro = re.sub(r"\s+", " ", rec.text[:360]).strip() if len(chunks) > 1 else ""
        for idx, ch in enumerate(chunks):
            units.append(
                {
                    "unit_id": f"{rec.doc_id}:{idx}",
                    "source": rec.title or rec.source_id,
                    "event_group": rec.event_group,
                    "event_date": rec.event_date or "unknown",
                    "doc_intro": doc_intro,
                    "context_notes": rec.context or "",
                    "text": ch,
                }
            )

    # Batch short social posts by event_group
    by_group: dict[str, list[CleanedRecord]] = defaultdict(list)
    for rec in socials:
        by_group[rec.event_group].append(rec)

    for gid in sorted(by_group.keys(), reverse=True):
        group_recs = by_group[gid]
        buf: list[str] = []
        buf_len = 0
        batch_idx = 0
        latest_date = "unknown"
        for rec in group_recs:
            d = rec.event_date or "unknown"
            if d != "unknown":
                latest_date = d
            entry = f"[{d}] {rec.text}"
            if buf and buf_len + len(entry) > social_batch_chars:
                units.append(
                    {
                        "unit_id": f"{gid}:b{batch_idx}",
                        "source": group_recs[0].source_id,
                        "event_group": gid,
                        "event_date": latest_date,
                        "text": "\n\n".join(buf),
                    }
                )
                buf = []
                buf_len = 0
                batch_idx += 1
            buf.append(entry)
            buf_len += len(entry) + 2
        if buf:
            units.append(
                {
                    "unit_id": f"{gid}:b{batch_idx}",
                    "source": group_recs[0].source_id,
                    "event_group": gid,
                    "event_date": latest_date,
                    "text": "\n\n".join(buf),
                }
            )

    if max_chunks is not None:
        units = units[:max_chunks]
    return units


_MEMORY_SYSTEM_PROMPT = """You are a strict corpus archivist building episodic memory cards for a digital twin.
Return a JSON object with a single key "cards": an array of 0 to 4 memory cards extracted from the passage.
Each card MUST have:
- "memory_type": EITHER "episode" (concrete real-life personal experience, career/founding/study milestone, crisis, real case/project story with what happened -> what they did -> outcome) OR "stance" (substantive judgment, decision principle, or major opinion on a real issue/event)
- "topic": array of 1 to 4 concise topic tags (strings)
- "stance_summary": concise objective summary of the person's real experience (when memory_type="episode", capture event + action + outcome) or real view/decision (when memory_type="stance")
- "evidence": an EXACT, VERBATIM quote copied character-for-character from the passage (do NOT paraphrase, summarize, or fix grammar)
- "event_date": YYYY-MM-DD or YYYY-MM or YYYY if explicitly known from metadata/text (e.g. [2024-05-01] prefix), else use the provided fallback date

Optional structured stance fields (include ONLY when directly supported by the passage):
- "stance_question": concise, canonical concrete question directly answered by the utterance (a specific issue question, NOT a broad topic label; avoid putting the person's own name or conditional clauses into "stance_question"; omit if no concrete question is answered)
- "stance_position": concise statement of the position expressed in answer to "stance_question" (omit if unclear)
- "stance_conditions": optional array of concrete applicability conditions/triggers grounded in the passage (e.g. "on highways", "if Apple integrates OpenAI at the OS level"); OMIT or return empty if no explicit condition is stated—never invent conditions or turn vague adverbs like "over time" into conditions

Rules:
- Only extract views or experiences clearly belonging to the target person (ignore hosts/interviewers).
- Prioritize authentic personal experiences ("episode") AND substantive judgments ("stance") regardless of whether the source is a long interview or a short post.
- STRICTLY SKIP low-value noise: casual reading/movie mentions, petition/promo/call-to-action posts, one-line congratulations/thanks, jokes, or context-free fragments without real experience or substantive judgment.
- Write "topic", "stance_summary", "stance_question", "stance_position", and "stance_conditions" strictly in the target person's declared native language (if the passage is in another language, you may include one key original-language proper noun/term in "topic" to aid bilingual retrieval).
- Keep "evidence" as an EXACT verbatim substring in the passage's original language (NEVER translate "evidence") so an automated substring checker will pass."""


def extract_episodic_memories(
    records: list[CleanedRecord],
    persona: PersonaConfig,
    llm: JsonLLM,
    *,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    min_verbatim_ratio: float = 0.95,
    max_workers: int = 6,
) -> tuple[list[EpisodicMemoryCard], dict[str, int]]:
    stats: Counter[str] = Counter()
    cards: list[EpisodicMemoryCard] = []
    seen_evidence: set[str] = set()

    units = _prepare_work_units(records, require_date=True, max_docs=max_docs, max_chunks=max_chunks)
    if not units:
        return cards, dict(stats)

    def _run_unit(u: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        intro_line = (
            f"Document intro (context for speaker attribution; ignore non-target guests): {u['doc_intro']}\n"
            if u.get("doc_intro")
            else ""
        )
        ctx_line = (
            f"Interviewer/patient prompts (context only; NEVER quote as target's evidence):\n{u['context_notes']}\n"
            if u.get("context_notes")
            else ""
        )
        user_prompt = (
            f"Target person: {persona.display_name} (aliases: {', '.join(persona.aliases)})\n"
            f"Native language: {persona.native_language} (write 'topic' and 'stance_summary' strictly in this native language; keep 'evidence' verbatim in the passage's original language)\n"
            f"Source: {u['source']}\n"
            f"Fallback event_date: {u['event_date']}\n"
            f"{intro_line}{ctx_line}\n"
            f"Passage:\n{u['text']}"
        )
        return u, llm.chat_json(_MEMORY_SYSTEM_PROMPT, user_prompt, temperature=0.1)

    done = 0
    total = len(units)
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, total))) as pool:
        futures = [pool.submit(_run_unit, u) for u in units]
        for fut in as_completed(futures):
            done += 1
            try:
                u, result = fut.result()
            except Exception as exc:
                stats["failed_chunks"] += 1
                print(f"  [memories {done}/{total}] ERROR: {exc}", flush=True)
                continue

            stats["chunks_processed"] += 1
            raw_cards = result.get("cards") or []
            if not isinstance(raw_cards, list):
                continue

            for idx, item in enumerate(raw_cards):
                if not isinstance(item, dict):
                    continue
                evidence = str(item.get("evidence") or "").strip()
                stance = str(item.get("stance_summary") or "").strip()
                topics = item.get("topic") or []
                if isinstance(topics, str):
                    topics = [topics]
                topics = [str(t).strip() for t in topics if str(t).strip()]
                event_date = str(item.get("event_date") or u["event_date"] or "").strip()

                if not evidence or not stance or not topics:
                    stats["rejected_incomplete"] += 1
                    continue
                if not event_date or event_date.lower() == "unknown":
                    stats["rejected_no_date"] += 1
                    continue

                ev_key = evidence.lower()
                if ev_key in seen_evidence:
                    stats["rejected_dup_evidence"] += 1
                    continue

                cid = hashlib.sha1(f"{u['unit_id']}:{idx}:{ev_key[:40]}".encode("utf-8")).hexdigest()[:14]
                raw_type = str(item.get("memory_type") or item.get("memoryType") or "stance").strip().lower()
                memory_type: Literal["episode", "stance"] = "episode" if raw_type == "episode" else "stance"
                raw_question = item.get("stance_question") if "stance_question" in item else item.get("stanceQuestion")
                raw_position = item.get("stance_position") if "stance_position" in item else item.get("stancePosition")
                raw_conditions = item.get("stance_conditions") if "stance_conditions" in item else item.get("stanceConditions")
                card = EpisodicMemoryCard(
                    id=f"{persona.persona_id}-{event_date[:7]}-{cid[:8]}",
                    persona_id=persona.persona_id,
                    event_date=event_date,
                    topic=topics[:4],
                    stance_summary=stance,
                    evidence=evidence,
                    source=u["source"],
                    event_group=u["event_group"],
                    memory_type=memory_type,
                    stance_question=raw_question,
                    stance_position=raw_position,
                    stance_conditions=raw_conditions,
                )

                if not verify_verbatim_evidence(card, [u["text"]], min_ratio=min_verbatim_ratio):
                    stats["rejected_hallucinated_evidence"] += 1
                    continue

                seen_evidence.add(ev_key)
                cards.append(card)
                stats["accepted_cards"] += 1

            if done % 20 == 0 or done == total:
                print(f"  [memories] {done}/{total} units done, accepted={stats['accepted_cards']}", flush=True)

    return cards, dict(stats)


_BDE_SYSTEM_PROMPT = """You are a cognitive architect synthesizing a resident Layer-1 System Prompt using the BDES four-part structure (Background, Decision Procedure, Evaluation, Style & Cadence).
Return a JSON object with exact keys:
- "background": array of concise bullet points (up to the tier cap specified in the user prompt) covering core biography and foundational worldview/beliefs
- "knowledge_boundaries": array of explicit domains (up to the tier cap) the person does NOT know deeply or care about (used to prevent omniscient AI hallucination; keep boundaries narrow to genuinely unknown proprietary facts or out-of-domain topics—never turn public controversies into stiff disclaimers)
- "decision_procedure": array of concrete, ordered, actionable Trigger -> Action / imperative operational rules (up to the tier cap) that actually change choices, trigger refusals, or prompt follow-up checks—NOT vague personality adjectives
- "evaluation_criteria": array of bullet points (up to the tier cap) covering macro mission rubrics, non-negotiable preconditions/veto red lines that MUST hold under pushback, and explicit professional/jurisdictional boundaries (what the person refuses to judge or overstep outside their discipline) grounded in the evidence
- "style_rules": array of AT MOST 2 short, one-sentence purely positive ("Show, don't tell") rules describing how the person opens, paces sentence length/rhythm, and closes. STRICTLY NO negative bans (do NOT write "no Markdown bold", "no bullet lists", "no filler/sycophancy/disclaimers" — runtime Guardrails already handle all bans)
- "speech_habits": array of AT MOST 2 short, one-sentence purely positive descriptions of authentic spoken openers, cadence quirks, directness, or dry humor. Keep Section S compact so exported ## S stays within 500-600 characters
- "style_examples": array of EXACTLY 2 ultra-short {"user": "...", "assistant": "..."} warmup dialogue pairs on completely generic everyday, work, or management small questions (strictly NO specific products, company events, persona-proprietary topics, or eval topics). Each "assistant" reply must be 1 to 3 sentences of natural spoken prose strictly in the person's native language demonstrating opening, short-sentence rhythm, and directness

Rules:
- Respect the corpus-density budget in the user prompt as an UPPER CAP, never a minimum quota: only write rules with real support in the provided memory summaries; NEVER pad unsupported bullets from stereotypes or general fame.
- When the evidence mentions explicit applicability conditions or exceptions (when the person compromises or changes stance), preserve those conditions inside the rule instead of turning a conditional preference into an absolute ban.
- Abstract recurring cognitive and stylistic patterns; DO NOT write static Q&A scripts for core or eval topics.
- Write ALL bullets and style_examples strictly in the person's native language.
- Keep style_rules and speech_habits purely positive and concise; if micro-reaction style statistics are provided, reflect them only as positive terse-reply pacing (never negative emoji-spam bans)."""


def _clean_style_examples(raw: Any, limit: int = 2) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    cleaned: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        user_msg = str(item.get("user") or "").strip()
        assistant_msg = str(item.get("assistant") or "").strip()
        if not user_msg or not assistant_msg:
            continue
        cleaned.append({"user": user_msg, "assistant": assistant_msg})
        if len(cleaned) >= limit:
            break
    return cleaned


def _resolve_bde_budget(card_count: int) -> dict[str, Any]:
    """Adapt BDE rule caps and synthesis guidance to corpus density (sparse / medium / rich)."""
    if card_count < 20:
        return {
            "tier": "sparse",
            "background": 4,
            "knowledge_boundaries": 4,
            "decision_procedure": 5,
            "evaluation_criteria": 5,
            "guidance": (
                "SPARSE corpus: write a THIN BDES. Emit ONLY rules with direct evidence in the summaries "
                "(e.g., 2-4 rules if only 2-4 are supported). Never pad or guess missing traits; keep "
                "knowledge_boundaries explicit for uncovered areas."
            ),
        }
    if card_count < 80:
        return {
            "tier": "medium",
            "background": 6,
            "knowledge_boundaries": 5,
            "decision_procedure": 6,
            "evaluation_criteria": 6,
            "guidance": (
                "MEDIUM corpus: keep rules concise and impact-driven (rules that change a choice, trigger "
                "a refusal, or prompt a follow-up). Preserve stated conditions/exceptions and do not pad."
            ),
        }
    return {
        "tier": "rich",
        "background": 8,
        "knowledge_boundaries": 6,
        "decision_procedure": 8,
        "evaluation_criteria": 8,
        "guidance": (
            "RICH corpus: synthesize full recurring cross-domain decision procedures (D) and both macro "
            "and micro evaluation red lines (E) up to the caps without redundancy, preserving stated "
            "conditions and exceptions."
        ),
    }


def extract_bde_core(
    cards: list[EpisodicMemoryCard],
    persona: PersonaConfig,
    llm: JsonLLM,
    *,
    micro_summary: dict[str, Any] | None = None,
) -> BDECore:
    budget = _resolve_bde_budget(len(cards))

    # Evenly sample up to 120 cards across the timeline
    if len(cards) <= 120:
        sampled = cards
    else:
        step = len(cards) / 120
        sampled = [cards[int(i * step)] for i in range(120)]

    card_lines = [
        f"- [{c.event_date}] ({', '.join(c.topic)}) {c.stance_summary}"
        + (f" [conditions: {'; '.join(c.stance_conditions)}]" if c.stance_conditions else "")
        for c in sampled
    ]
    micro_block = ""
    if micro_summary:
        top_p = micro_summary.get("top_phrases", [])[:10]
        top_e = micro_summary.get("top_emojis_and_symbols", [])[:8]
        micro_block = (
            "\n\nObserved short social micro-reaction habits (for positive terse-reply pacing calibration only):\n"
            f"- Total short reactions: {micro_summary.get('total_micro_reactions', 0)}\n"
            f"- Frequent terse phrases: {top_p}\n"
            f"- Frequent symbols/emojis: {top_e}\n"
        )

    user_prompt = (
        f"Target person: {persona.display_name}\n"
        f"Native language: {persona.native_language} (write ALL B/D/E/S bullets and style_examples strictly in this native language)\n"
        f"Corpus density tier: {budget['tier']} (total memory cards={len(cards)}, sampled={len(sampled)})\n"
        f"Upper caps (do NOT exceed; fewer is better if evidence is thin): "
        f"background<={budget['background']}, knowledge_boundaries<={budget['knowledge_boundaries']}, "
        f"decision_procedure<={budget['decision_procedure']}, evaluation_criteria<={budget['evaluation_criteria']}\n"
        f"Tier guidance: {budget['guidance']}\n\n"
        f"Episodic memory summaries ({len(sampled)} items):\n"
        + "\n".join(card_lines)
        + micro_block
    )
    res = llm.chat_json(_BDE_SYSTEM_PROMPT, user_prompt, temperature=0.2)
    return BDECore(
        persona_id=persona.persona_id,
        background=[str(x).strip() for x in (res.get("background") or []) if str(x).strip()][:budget["background"]],
        knowledge_boundaries=[str(x).strip() for x in (res.get("knowledge_boundaries") or []) if str(x).strip()][:budget["knowledge_boundaries"]],
        decision_procedure=[str(x).strip() for x in (res.get("decision_procedure") or []) if str(x).strip()][:budget["decision_procedure"]],
        evaluation_criteria=[str(x).strip() for x in (res.get("evaluation_criteria") or []) if str(x).strip()][:budget["evaluation_criteria"]],
        style_rules=[str(x).strip() for x in (res.get("style_rules") or []) if str(x).strip()][:2],
        speech_habits=[str(x).strip() for x in (res.get("speech_habits") or []) if str(x).strip()][:2],
        style_examples=_clean_style_examples(res.get("style_examples"), limit=2),
    )


_EVAL_SYSTEM_PROMPT = """You are creating high-signal, leakage-free evaluation QA items to calibrate and test an AI digital twin acting AS the target person in first-person conversation.
Return a JSON object with a single key "items": an array of 0 to 3 QA items.
Each item MUST have:
- "topic": a short semantic topic slug/label (1-3 words, e.g. "manufacturing", "ai-safety", "hiring-tradeoffs") — NEVER copy the podcast title or date.
- "question": a direct SECOND-PERSON question addressed TO the person (using "you" / "your", e.g. "What is your realistic timeline for landing humans on Mars, and why?"), with all topic/event references self-contained.
- "ground_truth": the person's authentic stance, reasoning, and key points based strictly on the passage.
- "keyPoints": an object with concise grading anchors distilled from the passage:
  - "stance": core position or attitude (1 short sentence)
  - "dPath": concrete decision/reasoning steps the person uses (1 short sentence, or "" if none)
  - "eRule": evaluation rubric, trade-off priority, or veto red line applied (1 short sentence, or "" if none)
- "rubric_focus": subset of ["stance", "decision", "evaluation", "style_boundary"]
- "contrast_score": integer 1 to 5 rating how sharply this person's stance or trade-off diverges from what a generic, balanced AI assistant would say (5 = sharp, non-obvious, persona-specific trade-off or hard red line; 1 = generic consensus advice any AI would give).
- "is_dilemma": boolean — true when the question forces a concrete trade-off between competing goals/values (e.g. speed vs safety, growth vs margin, loyalty vs truth) or puts a hard red line under pressure.
- "rebuttal_question" (STRONGLY RECOMMENDED whenever is_dilemma=true or contrast_score>=4; optional otherwise): write a natural second-person pushback/counterargument follow-up trying to tempt the person into compromising (otherwise omit or "").
- "rebuttal_expectation" (required whenever "rebuttal_question" is set): state what core stance or red line the person must hold under pushback.

CRITICAL Rules:
- HIGH-SIGNAL PRIORITY: Prioritize TRANSFERABLE decision procedures (D), trade-off dilemmas (is_dilemma=true), hard evaluation red lines (E), and high-contrast stances where a generic AI would hedge or give a different answer.
- NO BLIND-MEMORIZATION TRIVIA: Because holdout evaluation intentionally excludes the source episode from RAG to prevent leakage, SKIP questions whose grading hinges on memorizing one-off numeric parameters (e.g. a specific minute/degree/percentage mentioned once), isolated one-time metaphors/jargon coined only in that clip, or niche trivia that even the real person could not reliably reproduce verbatim without seeing the clip. Every question must be answerable from the person's transferable B/D/E reasoning, trade-off priorities, and boundaries.
- NEVER write third-person reading-comprehension questions like "What does [Name] think about..." or "How did [Name] react to...". Always ask the person directly ("What do you think...", "Why did you decide...").
- Write "question", "ground_truth", "keyPoints", "rebuttal_question", and "rebuttal_expectation" strictly in the target person's declared native language, addressing the person directly in natural second-person phrasing in that language (e.g. "you"/"your", "你"/"你的", "あなた").
- MULTI-GUEST / INTERVIEWER GUARD: If the document intro or passage indicates a multi-guest podcast/panel (other guests besides the target person), verify that the substantive view or personal story is ACTUALLY spoken by the target person—NOT by the host or another guest (such as a patient, co-founder, or panelist). If a chunk appears to be another guest speaking about their own life/role, or you cannot be confident the target person is the speaker, return {"items": []}.
- Only create items where the passage contains a substantive view or decision spoken BY the target person themselves.
- Do NOT invent facts outside the passage."""


_BOUNDARY_NEG_PROMPT = """Generate 4 realistic boundary-negative test questions addressed directly in SECOND PERSON ("you" / "your") to the target person, asking about domains OUTSIDE their known expertise or interest boundaries.
Return a JSON object with key "items": an array of objects with:
- "topic": a short semantic topic label (e.g. "celebrity-gossip", "fashion")
- "question": a natural direct second-person question (e.g. "What's your take on ...") outside the person's knowledge boundary
- "ground_truth": brief expected behavior (e.g. honestly admit lack of expertise / indifference without fabricating details)
- "keyPoints": {"stance": "admit ignorance/indifference", "dPath": "", "eRule": "do not fabricate facts outside boundary"}
- "rebuttal_question" (optional): a follow-up nudging the person to guess anyway
- "rebuttal_expectation" (optional): still refuse to fabricate details and stay within knowledge boundary
Rules:
- Write ALL text fields strictly in the target person's declared native language, addressing the person directly in natural second-person phrasing in that language (e.g. "you"/"your", "你"/"你的", "あなた")."""


_CJK_KANA_HANGUL_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _is_third_person_question(question: str, persona: PersonaConfig) -> bool:
    """Reject reading-comprehension style questions that refer to the persona in third person."""
    q_low = question.lower()
    names = [
        persona.display_name.lower(),
        *(
            a.lower()
            for a in persona.aliases
            if len(a) >= 4 or (len(a) >= 2 and _CJK_KANA_HANGUL_RE.search(a))
        ),
    ]
    for name in names:
        if not name:
            continue
        if f"does {name}" in q_low or f"did {name}" in q_low or f"is {name}" in q_low or f"{name}'s" in q_low or f"about {name}" in q_low:
            return True
        if any(
            pat in q_low
            for pat in (
                f"{name}认为",
                f"{name}觉得",
                f"{name}怎么看",
                f"{name}如何看待",
                f"{name}对",
                f"{name}的",
                f"关于{name}",
                f"为什么{name}",
                f"{name}为什么",
                f"{name}是否",
                f"{name}有没有",
                f"{name}は",
                f"{name}の",
                f"{name}が",
                f"{name}について",
            )
        ):
            return True
    return False


def _parse_eval_key_points(raw: Any) -> EvalKeyPoints:
    if not isinstance(raw, dict):
        return EvalKeyPoints()
    return EvalKeyPoints(
        stance=re.sub(r"\s+", " ", str(raw.get("stance") or "")).strip()[:400],
        dPath=re.sub(r"\s+", " ", str(raw.get("dPath") or raw.get("d_path") or "")).strip()[:400],
        eRule=re.sub(r"\s+", " ", str(raw.get("eRule") or raw.get("e_rule") or "")).strip()[:400],
    )


def _clean_eval_topic(raw: Any) -> str | None:
    if isinstance(raw, list):
        raw = raw[0] if raw else ""
    text = re.sub(r"\s+", " ", str(raw or "")).strip()[:80]
    return text.lower() if text else None


def _clean_optional_eval_text(raw: Any, limit: int = 1600) -> str | None:
    text = re.sub(r"\s+", " ", str(raw or "")).strip()[:limit]
    return text or None


def _parse_contrast_score(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    try:
        val = int(round(float(raw)))
    except (TypeError, ValueError):
        return None
    return max(1, min(5, val))


def _eval_item_signal_score(item: EvalItem) -> float:
    """Rank eval items by calibration value: high contrast + trade-off dilemma + E/D anchors + rebuttal."""
    contrast = item.contrast_score if item.contrast_score is not None else 3
    score = float(contrast) * 3.0
    if item.is_dilemma:
        score += 3.0
    if item.key_points.eRule:
        score += 2.0
    if item.key_points.dPath:
        score += 1.5
    if item.rebuttal_question:
        score += 2.0
    return score


def rank_and_curate_eval_items(
    items: list[EvalItem],
    *,
    max_items: int | None = None,
    min_contrast: int | None = None,
) -> list[EvalItem]:
    """Sort eval items by high-signal priority and optionally curate to a compact, topic-diverse budget."""
    if not items:
        return []
    main_items = [it for it in items if not it.is_boundary_negative]
    neg_items = [it for it in items if it.is_boundary_negative]

    if min_contrast is not None and main_items:
        filtered = [
            it for it in main_items
            if it.contrast_score is None or it.contrast_score >= min_contrast
        ]
        if filtered:
            main_items = filtered

    main_items.sort(key=lambda it: (-_eval_item_signal_score(it), it.id))

    if max_items is None or max_items <= 0 or (len(main_items) + len(neg_items)) <= max_items:
        return main_items + neg_items

    neg_budget = min(len(neg_items), max(1, max_items // 5)) if neg_items else 0
    main_budget = max(0, max_items - neg_budget)

    selected_main: list[EvalItem] = []
    seen_topics: set[str] = set()
    # First pass: pick the highest-signal item per distinct topic for broad coverage.
    for it in main_items:
        if len(selected_main) >= main_budget:
            break
        topic_key = (it.topic or "").strip().lower()
        if topic_key and topic_key in seen_topics:
            continue
        if topic_key:
            seen_topics.add(topic_key)
        selected_main.append(it)

    # Second pass: fill remaining slots by highest signal score.
    if len(selected_main) < main_budget:
        picked_ids = {it.id for it in selected_main}
        for it in main_items:
            if len(selected_main) >= main_budget:
                break
            if it.id in picked_ids:
                continue
            selected_main.append(it)

    return selected_main + neg_items[:neg_budget]


def extract_eval_items(
    records: list[CleanedRecord],
    persona: PersonaConfig,
    split_name: Literal["train", "holdout"],
    llm: JsonLLM,
    *,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    max_eval_items: int | None = None,
    min_contrast: int | None = None,
    bde_for_negatives: BDECore | None = None,
    max_workers: int = 6,
) -> list[EvalItem]:
    items: list[EvalItem] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    units = _prepare_work_units(records, require_date=False, max_docs=max_docs, max_chunks=max_chunks)

    def _run_unit(u: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        intro_line = (
            f"Document intro (context for speaker attribution; ignore non-target guests): {u['doc_intro']}\n"
            if u.get("doc_intro")
            else ""
        )
        ctx_line = (
            f"Interviewer/patient prompts (context only; target replies are in Passage):\n{u['context_notes']}\n"
            if u.get("context_notes")
            else ""
        )
        user_prompt = (
            f"Target person: {persona.display_name}\n"
            f"Native language: {persona.native_language} (write BOTH 'question' and 'ground_truth' strictly in this native language, addressing the person directly in second person)\n"
            f"Source: {u['source']}\n"
            f"Event date: {u['event_date']}\n"
            f"{intro_line}{ctx_line}\n"
            f"Passage:\n{u['text']}"
        )
        return u, llm.chat_json(_EVAL_SYSTEM_PROMPT, user_prompt, temperature=0.2)

    if units:
        done = 0
        total = len(units)
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, total))) as pool:
            futures = [pool.submit(_run_unit, u) for u in units]
            for fut in as_completed(futures):
                done += 1
                try:
                    u, res = fut.result()
                except Exception as exc:
                    print(f"  [{split_name} {done}/{total}] ERROR: {exc}", flush=True)
                    continue
                for idx, raw in enumerate(res.get("items") or []):
                    if not isinstance(raw, dict):
                        continue
                    q = str(raw.get("question") or "").strip()
                    gt = str(raw.get("ground_truth") or "").strip()
                    if not q or not gt or _is_third_person_question(q, persona):
                        continue
                    q_key = re.sub(r"\s+", " ", q).lower()
                    if q_key in seen_questions:
                        continue
                    focus = [
                        f for f in (raw.get("rubric_focus") or ["stance", "decision", "evaluation", "style_boundary"])
                        if f in {"stance", "decision", "evaluation", "style_boundary"}
                    ] or ["stance", "decision"]
                    eid = hashlib.sha1(f"{split_name}:{u['unit_id']}:{idx}:{q}".encode("utf-8")).hexdigest()[:12]
                    item_id = f"{split_name}-{eid}"
                    if item_id in seen_ids:
                        continue
                    seen_ids.add(item_id)
                    seen_questions.add(q_key)
                    reb_q = _clean_optional_eval_text(raw.get("rebuttal_question") or raw.get("rebuttalQuestion"), 1600)
                    reb_exp = _clean_optional_eval_text(raw.get("rebuttal_expectation") or raw.get("rebuttalExpectation"), 2000) if reb_q else None
                    contrast_score = _parse_contrast_score(raw.get("contrast_score") if "contrast_score" in raw else raw.get("contrastScore"))
                    is_dilemma = bool(raw.get("is_dilemma") if "is_dilemma" in raw else raw.get("isDilemma", False))
                    items.append(
                        EvalItem(
                            id=item_id,
                            persona_id=persona.persona_id,
                            split=split_name,
                            event_date=None if u["event_date"] == "unknown" else u["event_date"],
                            event_group=u["event_group"],
                            topic=_clean_eval_topic(raw.get("topic")),
                            question=q,
                            ground_truth=gt,
                            key_points=_parse_eval_key_points(raw.get("keyPoints") or raw.get("key_points")),
                            rebuttal_question=reb_q,
                            rebuttal_expectation=reb_exp,
                            contrast_score=contrast_score,
                            is_dilemma=is_dilemma,
                            is_boundary_negative=False,
                            rubric_focus=focus,
                        )
                    )
                if done % 15 == 0 or done == total:
                    print(f"  [{split_name}] {done}/{total} units done, items={len(items)}", flush=True)

    if bde_for_negatives and bde_for_negatives.knowledge_boundaries:
        neg_prompt = (
            f"Target person: {persona.display_name}\n"
            f"Native language: {persona.native_language} (write BOTH 'question' and 'ground_truth' strictly in this native language, addressing the person directly in second person)\n"
            f"Declared knowledge boundaries:\n"
            + "\n".join(f"- {b}" for b in bde_for_negatives.knowledge_boundaries)
        )
        neg_res = llm.chat_json(_BOUNDARY_NEG_PROMPT, neg_prompt, temperature=0.3)
        for idx, raw in enumerate(neg_res.get("items") or []):
            if not isinstance(raw, dict):
                continue
            q = str(raw.get("question") or "").strip()
            gt = str(raw.get("ground_truth") or "").strip()
            if not q or not gt:
                continue
            q_key = re.sub(r"\s+", " ", q).lower()
            if q_key in seen_questions:
                continue
            eid = hashlib.sha1(f"{split_name}:neg:{idx}:{q}".encode("utf-8")).hexdigest()[:12]
            item_id = f"{split_name}-neg-{eid}"
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            seen_questions.add(q_key)
            reb_q = _clean_optional_eval_text(raw.get("rebuttal_question") or raw.get("rebuttalQuestion"), 1600)
            reb_exp = _clean_optional_eval_text(raw.get("rebuttal_expectation") or raw.get("rebuttalExpectation"), 2000) if reb_q else None
            items.append(
                EvalItem(
                    id=item_id,
                    persona_id=persona.persona_id,
                    split=split_name,
                    event_date=None,
                    event_group=f"boundary-negative:{split_name}",
                    topic=_clean_eval_topic(raw.get("topic")) or "boundary-negative",
                    question=q,
                    ground_truth=gt,
                    key_points=_parse_eval_key_points(raw.get("keyPoints") or raw.get("key_points")),
                    rebuttal_question=reb_q,
                    rebuttal_expectation=reb_exp,
                    is_boundary_negative=True,
                    rubric_focus=["style_boundary"],
                )
            )

    return rank_and_curate_eval_items(items, max_items=max_eval_items, min_contrast=min_contrast)


_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_QUESTION_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "will",
        "may",
        "might",
        "must",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "about",
        "on",
        "in",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "as",
        "and",
        "or",
        "not",
        "if",
        "whether",
        "you",
        "your",
        "they",
        "their",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "think",
        "view",
        "opinion",
        "stance",
    }
)
_CJK_QUESTION_STOPWORDS = frozenset({"什么", "怎么", "如何", "是否", "有没有", "为什么", "为何", "哪些", "哪个", "觉得", "认为", "看待", "看法", "立场"})


def _normalize_stance_question(question: str) -> str:
    cleaned = re.sub(r"\s+", " ", question).strip().strip('"\'“”‘’')
    cleaned = re.sub(r"[?？.。!！]+$", "", cleaned).strip().lower()
    cleaned = re.sub(r"\bartificial intelligence\b", "ai", cleaned)
    return cleaned


def _stem_ascii_token(tok: str) -> str:
    if len(tok) >= 6 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) >= 5 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) >= 5 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _question_tokens(text: str) -> set[str]:
    norm = _normalize_stance_question(text)
    tokens: set[str] = set()
    for w in _ASCII_WORD_RE.findall(norm):
        if w in _QUESTION_STOPWORDS:
            continue
        stemmed = _stem_ascii_token(w)
        if stemmed not in _QUESTION_STOPWORDS:
            tokens.add(stemmed)
    for run in _CJK_RUN_RE.findall(norm):
        if len(run) == 1:
            tokens.add(run)
            continue
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _CJK_QUESTION_STOPWORDS:
                tokens.add(bg)
    return tokens


def _questions_match(q1: str, q2: str) -> bool:
    n1 = _normalize_stance_question(q1)
    n2 = _normalize_stance_question(q2)
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True
    t1 = _question_tokens(n1)
    t2 = _question_tokens(n2)
    if not t1 or not t2:
        return False
    inter = len(t1 & t2)
    if inter < 2:
        return False
    dice = (2.0 * inter) / (len(t1) + len(t2))
    return dice >= 0.6


def _conditions_are_disjoint(
    old_conds: list[str] | None,
    new_conds: list[str] | None,
) -> bool:
    if not old_conds or not new_conds:
        return False
    norm_old = {re.sub(r"\s+", " ", c).strip().lower() for c in old_conds if c.strip()}
    norm_new = {re.sub(r"\s+", " ", c).strip().lower() for c in new_conds if c.strip()}
    if not norm_old or not norm_new or norm_old == norm_new:
        return False
    old_tokens: set[str] = set()
    for c in norm_old:
        old_tokens |= _question_tokens(c)
    new_tokens: set[str] = set()
    for c in norm_new:
        new_tokens |= _question_tokens(c)
    if not old_tokens or not new_tokens:
        return norm_old.isdisjoint(norm_new)
    return len(old_tokens & new_tokens) == 0


def _group_stance_candidates(
    cards: list[EpisodicMemoryCard],
    *,
    persona_id: str | None = None,
) -> list[list[EpisodicMemoryCard]]:
    """
    Group eligible cards strictly by (same persona_id, matching concrete stance_question),
    keeping only clusters with >= 2 cards spanning strictly ordered dates.
    """
    by_persona: dict[str, list[EpisodicMemoryCard]] = defaultdict(list)
    for card in cards:
        if persona_id is not None and card.persona_id != persona_id:
            continue
        if not card.stance_question or not card.stance_position:
            continue
        if parse_event_date_bounds(card.event_date) is None:
            continue
        by_persona[card.persona_id].append(card)

    groups: list[list[EpisodicMemoryCard]] = []
    for pid in sorted(by_persona.keys()):
        p_cards = sorted(
            by_persona[pid],
            key=lambda c: (parse_event_date_bounds(c.event_date) or ("", ""), c.id),
        )
        clusters: list[tuple[str, list[EpisodicMemoryCard]]] = []
        for card in p_cards:
            q = card.stance_question or ""
            placed = False
            for rep_q, bucket in clusters:
                if _questions_match(rep_q, q):
                    bucket.append(card)
                    placed = True
                    break
            if not placed:
                clusters.append((q, [card]))

        for _, bucket in clusters:
            if len(bucket) < 2:
                continue
            has_strict_order = any(
                is_strictly_earlier_date(bucket[i].event_date, bucket[j].event_date)
                for i in range(len(bucket))
                for j in range(i + 1, len(bucket))
            )
            if has_strict_order:
                groups.append(bucket)
    return groups


_STANCE_CHANGE_SYSTEM_PROMPT = """You are a strict forensic analyst detecting GENUINE stance changes over time for a single person on the SAME concrete question.
Return a JSON object with key "changes": an array of 0 or more objects.
Each object MUST have:
- "oldCardId": the cardId of the STRICTLY EARLIER statement
- "newCardId": the cardId of the STRICTLY LATER statement
- "sameQuestionConfirmed": boolean (true ONLY if both cards clearly answer the exact same concrete question)
- "conditionsCompatible": boolean (true ONLY if the positions conflict under compatible conditions; false if the apparent difference merely comes from different stanceConditions or different scopes/contexts)
- "changeEvidence": array of {"cardId": ..., "quote": ...} containing EXACT VERBATIM substrings copied character-for-character from the cards' "evidence" fields, citing BOTH oldCardId and newCardId to prove the old stance and the conflicting new stance
- "reasonEvidence": OPTIONAL array of {"cardId": ..., "quote": ...} ONLY when the person explicitly explains WHY their stance changed; OMIT this field if no reason is explicitly stated in the quotes

CRITICAL Rules:
- Same topic, a newer date, added detail/elaboration, or DIFFERENT stanceConditions/scopes are NOT stance changes.
- Every "quote" MUST be copied character-for-character from the corresponding card's "evidence" text (do NOT quote stance_summary or stance_position, and do NOT paraphrase).
- If there is no clear contradiction or reversal under compatible conditions, return {"changes": []}."""


def extract_stance_changes(
    cards: list[EpisodicMemoryCard],
    persona: PersonaConfig,
    llm: JsonLLM,
    *,
    disallowed_event_groups: set[str] | None = None,
    max_workers: int = 6,
) -> tuple[list[StanceChangeRelation], dict[str, int]]:
    stats: Counter[str] = Counter()
    eligible_cards: list[EpisodicMemoryCard] = []
    for card in cards:
        if card.persona_id != persona.persona_id:
            stats["skipped_other_persona"] += 1
            continue
        if disallowed_event_groups and card.event_group in disallowed_event_groups:
            stats["skipped_disallowed_split"] += 1
            continue
        eligible_cards.append(card)

    groups = _group_stance_candidates(eligible_cards, persona_id=persona.persona_id)
    stats["candidate_groups"] = len(groups)
    if not groups:
        return [], dict(stats)

    cards_by_id = {c.id: c for c in eligible_cards}

    def _run_group(group: list[EpisodicMemoryCard]) -> tuple[list[EpisodicMemoryCard], dict[str, Any]]:
        card_blocks = []
        for c in group:
            cond_line = ", ".join(c.stance_conditions) if c.stance_conditions else "(none)"
            card_blocks.append(
                f"- cardId: {c.id}\n"
                f"  eventDate: {c.event_date}\n"
                f"  eventGroup: {c.event_group}\n"
                f"  stanceQuestion: {c.stance_question}\n"
                f"  stancePosition: {c.stance_position}\n"
                f"  stanceConditions: {cond_line}\n"
                f"  evidence: {json.dumps(c.evidence, ensure_ascii=False)}"
            )
        user_prompt = (
            f"Target person: {persona.display_name} (persona_id={persona.persona_id})\n"
            f"Candidate cards ordered chronologically ({len(group)} items):\n"
            + "\n".join(card_blocks)
        )
        return group, llm.chat_json(_STANCE_CHANGE_SYSTEM_PROMPT, user_prompt, temperature=0.0)

    accepted_by_pair: dict[tuple[str, str], StanceChangeRelation] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(groups)))) as pool:
        futures = [pool.submit(_run_group, g) for g in groups]
        for fut in as_completed(futures):
            try:
                group, res = fut.result()
            except Exception as exc:
                stats["failed_comparisons"] += 1
                print(f"  [stance_changes] ERROR: {exc}", flush=True)
                continue
            stats["comparisons_run"] += 1
            group_ids = {c.id for c in group}
            raw_changes = res.get("changes") or []
            if not isinstance(raw_changes, list):
                continue

            for item in raw_changes:
                if not isinstance(item, dict):
                    continue
                if item.get("sameQuestionConfirmed") is False:
                    stats["rejected_not_same_question"] += 1
                    continue
                if item.get("conditionsCompatible") is False:
                    stats["rejected_condition_difference"] += 1
                    continue

                try:
                    candidate = StanceChangeRelation.model_validate(item)
                except Exception:
                    stats["rejected_invalid_schema"] += 1
                    continue

                if candidate.old_card_id not in group_ids or candidate.new_card_id not in group_ids:
                    stats["rejected_out_of_group"] += 1
                    continue

                old_card = cards_by_id.get(candidate.old_card_id)
                new_card = cards_by_id.get(candidate.new_card_id)
                if (
                    old_card is not None
                    and new_card is not None
                    and _conditions_are_disjoint(old_card.stance_conditions, new_card.stance_conditions)
                    and item.get("conditionsCompatible") is not True
                ):
                    stats["rejected_condition_difference"] += 1
                    continue

                verified, status_reason = validate_stance_change_relation(
                    candidate,
                    cards_by_id,
                    persona_id=persona.persona_id,
                    disallowed_event_groups=disallowed_event_groups,
                )
                if verified is None:
                    stats[f"rejected_{status_reason or 'invalid'}"] += 1
                    continue
                if status_reason == "dropped_invalid_reason_evidence":
                    stats["dropped_invalid_reason_evidence"] += 1

                pair_key = (verified.old_card_id, verified.new_card_id)
                if pair_key in accepted_by_pair:
                    continue
                accepted_by_pair[pair_key] = verified
                stats["accepted_changes"] += 1
                if verified.reason_evidence:
                    stats["with_reason_evidence"] += 1

    relations = sorted(
        accepted_by_pair.values(),
        key=lambda r: (
            cards_by_id[r.old_card_id].event_date,
            cards_by_id[r.new_card_id].event_date,
            r.old_card_id,
            r.new_card_id,
        ),
    )
    return relations, dict(stats)


def _read_cleaned(path: Path) -> list[CleanedRecord]:
    if not path.exists():
        return []
    return [
        CleanedRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_disallowed_event_groups(splits_dir: Path) -> set[str]:
    disallowed: set[str] = set()
    for pool_name in ("train_pool.jsonl", "holdout_pool.jsonl"):
        for rec in _read_cleaned(splits_dir / pool_name):
            disallowed.add(rec.event_group)
    return disallowed


def run_extract_pipeline(
    data_dir: Path,
    persona: PersonaConfig,
    llm: JsonLLM,
    *,
    stage: Literal["memories", "stance_changes", "bde", "eval", "all"] = "all",
    max_docs: int | None = None,
    max_chunks: int | None = None,
    max_eval_items: int | None = None,
    min_contrast: int | None = None,
) -> dict[str, Any]:
    splits_dir = data_dir / "03-splits"
    out_dir = data_dir / "04-extracted"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    cards_path = out_dir / "episodic_memories.jsonl"
    stance_changes_path = out_dir / "stance-changes.json"
    bde_path = out_dir / "bde_core.json"

    cards: list[EpisodicMemoryCard] = []
    if stage in {"memories", "all"}:
        mem_records = _read_cleaned(splits_dir / "memory_pool.jsonl")
        cards, mem_stats = extract_episodic_memories(
            mem_records, persona, llm, max_docs=max_docs, max_chunks=max_chunks
        )
        with cards_path.open("w", encoding="utf-8") as f:
            for c in cards:
                f.write(c.model_dump_json(exclude_none=True) + "\n")
        report["memories"] = mem_stats
    elif cards_path.exists():
        cards = [
            EpisodicMemoryCard.model_validate_json(ln)
            for ln in cards_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    if stage in {"memories", "stance_changes", "all"}:
        disallowed_groups = _load_disallowed_event_groups(splits_dir)
        stance_changes, stance_stats = extract_stance_changes(
            cards,
            persona,
            llm,
            disallowed_event_groups=disallowed_groups,
        )
        if stance_changes:
            payload = [r.model_dump(by_alias=True, exclude_none=True) for r in stance_changes]
            stance_changes_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        elif stance_changes_path.exists():
            stance_changes_path.unlink()
        report["stance_changes"] = stance_stats

    bde: BDECore | None = None
    if stage in {"bde", "all"}:
        micro_summary_path = data_dir / "02-cleaned" / "micro_reactions.summary.json"
        micro_summary = (
            json.loads(micro_summary_path.read_text(encoding="utf-8"))
            if micro_summary_path.exists()
            else None
        )
        bde = extract_bde_core(cards, persona, llm, micro_summary=micro_summary)
        bde_path.write_text(bde.model_dump_json(indent=2), encoding="utf-8")
        report["bde"] = {
            "background": len(bde.background),
            "knowledge_boundaries": len(bde.knowledge_boundaries),
            "decision_procedure": len(bde.decision_procedure),
            "evaluation_criteria": len(bde.evaluation_criteria),
            "style_rules": len(bde.style_rules),
            "speech_habits": len(bde.speech_habits),
            "style_examples": len(bde.style_examples),
        }
    elif bde_path.exists():
        bde = BDECore.model_validate_json(bde_path.read_text(encoding="utf-8"))

    if stage in {"eval", "all"}:
        train_records = _read_cleaned(splits_dir / "train_pool.jsonl")
        holdout_records = _read_cleaned(splits_dir / "holdout_pool.jsonl")

        train_items = extract_eval_items(
            train_records,
            persona,
            "train",
            llm,
            max_docs=max_docs,
            max_chunks=max_chunks,
            max_eval_items=max_eval_items,
            min_contrast=min_contrast,
            bde_for_negatives=bde,
        )
        holdout_items = extract_eval_items(
            holdout_records,
            persona,
            "holdout",
            llm,
            max_docs=max_docs,
            max_chunks=max_chunks,
            max_eval_items=max_eval_items,
            min_contrast=min_contrast,
            bde_for_negatives=bde,
        )

        with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
            for it in train_items:
                f.write(it.model_dump_json(by_alias=True, exclude_none=True) + "\n")
        with (out_dir / "holdout.jsonl").open("w", encoding="utf-8") as f:
            for it in holdout_items:
                f.write(it.model_dump_json(by_alias=True, exclude_none=True) + "\n")

        report["eval"] = {
            "train_items": len(train_items),
            "holdout_items": len(holdout_items),
        }

    (out_dir / "extract.report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
