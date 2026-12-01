from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal, Protocol

from ..config import PersonaConfig
from ..schemas import BDECore, CleanedRecord, EpisodicMemoryCard, EvalItem
from .validate import verify_verbatim_evidence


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
    for rec in long_form:
        for idx, ch in enumerate(chunk_text(rec.text)):
            units.append(
                {
                    "unit_id": f"{rec.doc_id}:{idx}",
                    "source": rec.title or rec.source_id,
                    "event_group": rec.event_group,
                    "event_date": rec.event_date or "unknown",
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
- "topic": array of 1 to 4 concise topic tags (strings)
- "stance_summary": concise objective summary of the person's real view, decision, or stance on a concrete event/product/issue
- "evidence": an EXACT, VERBATIM quote copied character-for-character from the passage (do NOT paraphrase, summarize, or fix grammar)
- "event_date": YYYY-MM-DD or YYYY-MM or YYYY if explicitly known from metadata/text (e.g. [2024-05-01] prefix), else use the provided fallback date

Rules:
- Only extract views clearly belonging to the target person (ignore hosts/interviewers).
- Skip generic filler, small talk, or content without a clear opinion/fact.
- Write "topic" and "stance_summary" strictly in the target person's declared native language (if the passage is in another language, you may include one key original-language proper noun/term in "topic" to aid bilingual retrieval).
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
        user_prompt = (
            f"Target person: {persona.display_name} (aliases: {', '.join(persona.aliases)})\n"
            f"Native language: {persona.native_language} (write 'topic' and 'stance_summary' strictly in this native language; keep 'evidence' verbatim in the passage's original language)\n"
            f"Source: {u['source']}\n"
            f"Fallback event_date: {u['event_date']}\n\n"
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
                card = EpisodicMemoryCard(
                    id=f"{persona.persona_id}-{event_date[:7]}-{cid[:8]}",
                    persona_id=persona.persona_id,
                    event_date=event_date,
                    topic=topics[:4],
                    stance_summary=stance,
                    evidence=evidence,
                    source=u["source"],
                    event_group=u["event_group"],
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
- "background": array of 4 to 8 concise bullet points covering core biography and foundational worldview/beliefs
- "knowledge_boundaries": array of 3 to 6 explicit domains the person does NOT know deeply or care about (used to prevent omniscient AI hallucination; keep boundaries narrow to genuinely unknown proprietary facts or out-of-domain topics—never turn public controversies into stiff disclaimers)
- "decision_procedure": array of 5 to 8 concrete, ordered, actionable Trigger -> Action / imperative operational rules (how to dissect new or unfamiliar problems from physical/economic limits, cut requirements or bureaucracy, weigh cost/speed/safety, and handle pushback)—NOT vague personality adjectives
- "evaluation_criteria": array of 5 to 8 bullet points covering BOTH macro mission rubrics AND micro operational/engineering veto red lines (anti-crutch, scalability, empirical/physical metrics over optics or consensus, never caving without concrete evidence)
- "style_rules": array of AT MOST 2 short, one-sentence purely positive ("Show, don't tell") rules describing how the person opens, paces sentence length/rhythm, and closes. STRICTLY NO negative bans (do NOT write "no Markdown bold", "no bullet lists", "no filler/sycophancy/disclaimers" — runtime Guardrails already handle all bans)
- "speech_habits": array of AT MOST 2 short, one-sentence purely positive descriptions of authentic spoken openers, cadence quirks, directness, or dry humor. Keep Section S compact so exported ## S stays within 500-600 characters
- "style_examples": array of EXACTLY 2 ultra-short {"user": "...", "assistant": "..."} warmup dialogue pairs on completely generic everyday, work, or management small questions (strictly NO specific products, company events, persona-proprietary topics, or eval topics). Each "assistant" reply must be 1 to 3 sentences of natural spoken prose strictly in the person's native language demonstrating opening, short-sentence rhythm, and directness

Rules:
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


def extract_bde_core(
    cards: list[EpisodicMemoryCard],
    persona: PersonaConfig,
    llm: JsonLLM,
    *,
    micro_summary: dict[str, Any] | None = None,
) -> BDECore:
    # Evenly sample up to 120 cards across the timeline
    if len(cards) <= 120:
        sampled = cards
    else:
        step = len(cards) / 120
        sampled = [cards[int(i * step)] for i in range(120)]

    card_lines = [
        f"- [{c.event_date}] ({', '.join(c.topic)}) {c.stance_summary}"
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
        f"Native language: {persona.native_language} (write ALL B/D/E/S bullets and style_examples strictly in this native language)\n\n"
        f"Episodic memory summaries ({len(sampled)} items):\n"
        + "\n".join(card_lines)
        + micro_block
    )
    res = llm.chat_json(_BDE_SYSTEM_PROMPT, user_prompt, temperature=0.2)
    return BDECore(
        persona_id=persona.persona_id,
        background=[str(x).strip() for x in (res.get("background") or []) if str(x).strip()],
        knowledge_boundaries=[str(x).strip() for x in (res.get("knowledge_boundaries") or []) if str(x).strip()],
        decision_procedure=[str(x).strip() for x in (res.get("decision_procedure") or []) if str(x).strip()],
        evaluation_criteria=[str(x).strip() for x in (res.get("evaluation_criteria") or []) if str(x).strip()],
        style_rules=[str(x).strip() for x in (res.get("style_rules") or []) if str(x).strip()][:2],
        speech_habits=[str(x).strip() for x in (res.get("speech_habits") or []) if str(x).strip()][:2],
        style_examples=_clean_style_examples(res.get("style_examples"), limit=2),
    )


_EVAL_SYSTEM_PROMPT = """You are creating leakage-free evaluation QA items to test an AI digital twin acting AS the target person in first-person conversation.
Return a JSON object with a single key "items": an array of 0 to 3 QA items.
Each item MUST have:
- "question": a direct SECOND-PERSON question addressed TO the person (using "you" / "your", e.g. "What is your realistic timeline for landing humans on Mars, and why?"), with all topic/event references self-contained.
- "ground_truth": the person's authentic stance, reasoning, and key points based strictly on the passage
- "rubric_focus": subset of ["stance", "decision", "evaluation", "style_boundary"]

CRITICAL Rules:
- NEVER write third-person reading-comprehension questions like "What does [Name] think about..." or "How did [Name] react to...". Always ask the person directly ("What do you think...", "Why did you decide...").
- Write BOTH "question" and "ground_truth" strictly in the target person's declared native language, addressing the person directly in natural second-person phrasing in that language (e.g. "you"/"your", "你"/"你的", "あなた").
- Only create items where the passage contains a substantive view or decision spoken BY the target person themselves.
- Do NOT invent facts outside the passage."""


_BOUNDARY_NEG_PROMPT = """Generate 4 realistic boundary-negative test questions addressed directly in SECOND PERSON ("you" / "your") to the target person, asking about domains OUTSIDE their known expertise or interest boundaries.
Return a JSON object with key "items": an array of objects with:
- "question": a natural direct second-person question (e.g. "What's your take on ...") outside the person's knowledge boundary
- "ground_truth": brief expected behavior (e.g. honestly admit lack of expertise / indifference without fabricating details)
Rules:
- Write BOTH "question" and "ground_truth" strictly in the target person's declared native language, addressing the person directly in natural second-person phrasing in that language (e.g. "you"/"your", "你"/"你的", "あなた")."""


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


def extract_eval_items(
    records: list[CleanedRecord],
    persona: PersonaConfig,
    split_name: Literal["train", "holdout"],
    llm: JsonLLM,
    *,
    max_docs: int | None = None,
    max_chunks: int | None = None,
    bde_for_negatives: BDECore | None = None,
    max_workers: int = 6,
) -> list[EvalItem]:
    items: list[EvalItem] = []
    units = _prepare_work_units(records, require_date=False, max_docs=max_docs, max_chunks=max_chunks)

    def _run_unit(u: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        user_prompt = (
            f"Target person: {persona.display_name}\n"
            f"Native language: {persona.native_language} (write BOTH 'question' and 'ground_truth' strictly in this native language, addressing the person directly in second person)\n"
            f"Source: {u['source']}\n"
            f"Event date: {u['event_date']}\n\n"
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
                    focus = [
                        f for f in (raw.get("rubric_focus") or ["stance", "decision", "evaluation", "style_boundary"])
                        if f in {"stance", "decision", "evaluation", "style_boundary"}
                    ] or ["stance", "decision"]
                    eid = hashlib.sha1(f"{split_name}:{u['unit_id']}:{idx}:{q}".encode("utf-8")).hexdigest()[:12]
                    items.append(
                        EvalItem(
                            id=f"{split_name}-{eid}",
                            persona_id=persona.persona_id,
                            split=split_name,
                            event_date=None if u["event_date"] == "unknown" else u["event_date"],
                            event_group=u["event_group"],
                            question=q,
                            ground_truth=gt,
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
            eid = hashlib.sha1(f"{split_name}:neg:{idx}:{q}".encode("utf-8")).hexdigest()[:12]
            items.append(
                EvalItem(
                    id=f"{split_name}-neg-{eid}",
                    persona_id=persona.persona_id,
                    split=split_name,
                    event_date=None,
                    event_group=f"boundary-negative:{split_name}",
                    question=q,
                    ground_truth=gt,
                    is_boundary_negative=True,
                    rubric_focus=["style_boundary"],
                )
            )

    return items


def _read_cleaned(path: Path) -> list[CleanedRecord]:
    if not path.exists():
        return []
    return [
        CleanedRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_extract_pipeline(
    data_dir: Path,
    persona: PersonaConfig,
    llm: JsonLLM,
    *,
    stage: Literal["memories", "bde", "eval", "all"] = "all",
    max_docs: int | None = None,
    max_chunks: int | None = None,
) -> dict[str, Any]:
    splits_dir = data_dir / "03-splits"
    out_dir = data_dir / "04-extracted"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    cards_path = out_dir / "episodic_memories.jsonl"
    bde_path = out_dir / "bde_core.json"

    cards: list[EpisodicMemoryCard] = []
    if stage in {"memories", "all"}:
        mem_records = _read_cleaned(splits_dir / "memory_pool.jsonl")
        cards, mem_stats = extract_episodic_memories(
            mem_records, persona, llm, max_docs=max_docs, max_chunks=max_chunks
        )
        with cards_path.open("w", encoding="utf-8") as f:
            for c in cards:
                f.write(c.model_dump_json() + "\n")
        report["memories"] = mem_stats
    elif cards_path.exists():
        cards = [
            EpisodicMemoryCard.model_validate_json(ln)
            for ln in cards_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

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
            train_records, persona, "train", llm, max_docs=max_docs, max_chunks=max_chunks, bde_for_negatives=bde
        )
        holdout_items = extract_eval_items(
            holdout_records, persona, "holdout", llm, max_docs=max_docs, max_chunks=max_chunks, bde_for_negatives=bde
        )

        with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
            for it in train_items:
                f.write(it.model_dump_json() + "\n")
        with (out_dir / "holdout.jsonl").open("w", encoding="utf-8") as f:
            for it in holdout_items:
                f.write(it.model_dump_json() + "\n")

        report["eval"] = {
            "train_items": len(train_items),
            "holdout_items": len(holdout_items),
        }

    (out_dir / "extract.report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
