from __future__ import annotations

import re
from typing import Any, Literal
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


SourceKind = Literal["hf_podcast", "hf_earnings", "tweets_json", "local_text"]
ContentKind = Literal["interview", "earnings", "social", "document"]
SplitName = Literal["memory_pool", "train_pool", "holdout_pool"]


class RawRecord(BaseModel):
    """Unified raw record emitted by any data source adapter before cleaning."""

    record_id: str
    persona_id: str
    source_id: str
    source_type: SourceKind
    content_kind: ContentKind
    event_group: str = Field(
        description="Grouping key (e.g. episode id, earnings quarter, or date bucket) used for leakage-free splitting."
    )
    event_date: str | None = Field(
        default=None,
        description="Raw date string from source; normalized to YYYY-MM-DD or YYYY-MM during cleaning.",
    )
    title: str | None = None
    speaker: str | None = None
    text: str
    context: str | None = Field(
        default=None,
        description="Optional parent prompt / interviewer question / replied-to tweet.",
    )
    is_retweet: bool = False
    is_reply: bool = False
    has_reply_context: bool = False
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CleanedRecord(BaseModel):
    """Deterministically cleaned, deduplicated record ready for leakage-free splitting and extraction."""

    doc_id: str
    persona_id: str
    source_id: str
    content_kind: ContentKind
    event_group: str
    event_date: str | None = Field(
        default=None,
        description="Normalized ISO date (YYYY-MM-DD, YYYY-MM, or YYYY).",
    )
    title: str | None = None
    text: str = Field(description="Cleaned text preserving original wording for verbatim evidence checks.")
    context: str | None = None
    word_count: int
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MicroReactionRecord(BaseModel):
    """Short social micro-reactions (emoji, single-word, terse replies) separated from main RAG corpus."""

    doc_id: str
    persona_id: str
    source_id: str
    event_group: str
    event_date: str | None = None
    text: str
    context: str | None = None
    has_context: bool = False
    word_count: int
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def _normalize_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    return cleaned or None


def _normalize_optional_conditions(value: Any) -> list[str] | None:
    if value is None:
        return None
    raw_items = [value] if isinstance(value, str) else list(value) if isinstance(value, (list, tuple)) else []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        norm = _normalize_optional_text(item)
        if not norm:
            continue
        key = norm.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(norm)
    return cleaned or None


class EpisodicMemoryCard(BaseModel):
    """Layer 2: Hybrid-RAG episodic memory card with mandatory eventDate and verbatim evidence."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    persona_id: str
    event_date: str = Field(description="Real occurrence date (YYYY-MM-DD or YYYY-MM) to prevent stale stance override.")
    topic: list[str] = Field(min_length=1)
    stance_summary: str
    evidence: str = Field(description="Exact verbatim quote from the persona, verified against cleaned source text.")
    source: str
    event_group: str
    memory_type: Literal["episode", "stance"] = Field(
        default="stance",
        validation_alias=AliasChoices("memory_type", "memoryType"),
        description="Layered RAG memory type: 'episode' for concrete personal life/career experiences & cases, 'stance' for substantive views/judgments.",
    )
    stance_question: str | None = Field(
        default=None,
        validation_alias=AliasChoices("stance_question", "stanceQuestion"),
        description="Optional concrete question directly answered by this statement.",
    )
    stance_position: str | None = Field(
        default=None,
        validation_alias=AliasChoices("stance_position", "stancePosition"),
        description="Optional concise stance/position expressed on stance_question.",
    )
    stance_conditions: list[str] | None = Field(
        default=None,
        validation_alias=AliasChoices("stance_conditions", "stanceConditions"),
        description="Optional evidence-grounded applicability conditions; omitted when absent.",
    )

    @field_validator("stance_question", "stance_position", mode="before")
    @classmethod
    def _validate_optional_stance_text(cls, value: Any) -> str | None:
        return _normalize_optional_text(value)

    @field_validator("stance_conditions", mode="before")
    @classmethod
    def _validate_stance_conditions(cls, value: Any) -> list[str] | None:
        return _normalize_optional_conditions(value)


class StanceEvidenceQuote(BaseModel):
    """Verbatim quote reference pointing back to an episodic memory card."""

    model_config = ConfigDict(populate_by_name=True)

    card_id: str = Field(
        serialization_alias="cardId",
        validation_alias=AliasChoices("cardId", "card_id"),
    )
    quote: str

    @field_validator("card_id", "quote", mode="before")
    @classmethod
    def _validate_non_empty_str(cls, value: Any) -> str:
        cleaned = re.sub(r"\s+", " ", str(value or "")).strip()
        if not cleaned:
            raise ValueError("cardId and quote must be non-empty")
        return cleaned


class StanceChangeRelation(BaseModel):
    """Evidence-verified stance change edge between an earlier and a later memory card."""

    model_config = ConfigDict(populate_by_name=True)

    old_card_id: str = Field(
        serialization_alias="oldCardId",
        validation_alias=AliasChoices("oldCardId", "old_card_id"),
    )
    new_card_id: str = Field(
        serialization_alias="newCardId",
        validation_alias=AliasChoices("newCardId", "new_card_id"),
    )
    change_evidence: list[StanceEvidenceQuote] = Field(
        min_length=1,
        serialization_alias="changeEvidence",
        validation_alias=AliasChoices("changeEvidence", "change_evidence"),
    )
    reason_evidence: list[StanceEvidenceQuote] | None = Field(
        default=None,
        serialization_alias="reasonEvidence",
        validation_alias=AliasChoices("reasonEvidence", "reason_evidence"),
    )

    @field_validator("old_card_id", "new_card_id", mode="before")
    @classmethod
    def _validate_card_id(cls, value: Any) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("card ID must be non-empty")
        return cleaned

    @field_validator("reason_evidence", mode="before")
    @classmethod
    def _validate_reason_evidence(cls, value: Any) -> list[Any] | None:
        if not value:
            return None
        return list(value)


class BDECore(BaseModel):
    """Layer 1: Resident core cognition prompt following the BDES four-part structure."""

    persona_id: str
    background: list[str] = Field(default_factory=list, description="Core biography and foundational beliefs.")
    knowledge_boundaries: list[str] = Field(
        default_factory=list,
        description="Explicit domains the persona does not know or care about (anti-hallucination boundary).",
    )
    decision_procedure: list[str] = Field(
        default_factory=list,
        description="Ordered, actionable decision steps for how the persona dissects problems, controversies, and uncertainty.",
    )
    evaluation_criteria: list[str] = Field(
        default_factory=list,
        description="Macro rubrics and micro engineering/operational veto red lines.",
    )
    style_rules: list[str] = Field(
        default_factory=list,
        description="Up to 2 concise positive S-layer rules describing spoken opening, sentence rhythm, and closing.",
    )
    speech_habits: list[str] = Field(
        default_factory=list,
        description="Up to 2 concise positive descriptions of authentic spoken openers, cadence quirks, and directness.",
    )
    style_examples: list[dict[str, str]] = Field(
        default_factory=list,
        description="1-2 short topic-independent Q&A warmup pairs ({'user': ..., 'assistant': ...}) demonstrating the persona's natural spoken cadence without touching any eval topic.",
    )


class EvalKeyPoints(BaseModel):
    """Structured rubric anchors used by the four-dim twin evaluator."""

    model_config = ConfigDict(populate_by_name=True)

    stance: str = ""
    dPath: str = Field(default="", validation_alias=AliasChoices("dPath", "d_path"))
    eRule: str = Field(default="", validation_alias=AliasChoices("eRule", "e_rule"))


class EvalItem(BaseModel):
    """Layer 3: Leakage-free train/holdout QA item for gradient-free calibration loop."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    persona_id: str
    split: Literal["train", "holdout"]
    event_date: str | None = None
    event_group: str
    topic: str | None = Field(
        default=None,
        description="Short semantic topic label (e.g. 'ai-safety', 'manufacturing') independent of source title.",
    )
    question: str
    ground_truth: str
    key_points: EvalKeyPoints = Field(
        default_factory=EvalKeyPoints,
        serialization_alias="keyPoints",
        validation_alias=AliasChoices("keyPoints", "key_points"),
    )
    rebuttal_question: str | None = Field(
        default=None,
        validation_alias=AliasChoices("rebuttal_question", "rebuttalQuestion"),
        description="Optional round-2 pushback/temptation follow-up question to stress-test stance stability.",
    )
    rebuttal_expectation: str | None = Field(
        default=None,
        validation_alias=AliasChoices("rebuttal_expectation", "rebuttalExpectation"),
        description="Optional expected bottom-line behavior under round-2 rebuttal.",
    )
    contrast_score: int | None = Field(
        default=None,
        ge=1,
        le=5,
        validation_alias=AliasChoices("contrast_score", "contrastScore"),
        description="Optional 1-5 score of how sharply the persona's answer diverges from generic AI consensus.",
    )
    is_dilemma: bool = Field(
        default=False,
        validation_alias=AliasChoices("is_dilemma", "isDilemma"),
        description="True when the question forces a trade-off between competing goals or tests a hard red line.",
    )
    is_boundary_negative: bool = Field(
        default=False,
        description="True if testing whether the twin properly admits ignorance outside its knowledge boundary.",
    )
    rubric_focus: list[Literal["stance", "decision", "evaluation", "style_boundary"]] = Field(
        default_factory=lambda: ["stance", "decision", "evaluation", "style_boundary"]
    )
