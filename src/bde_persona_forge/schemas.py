from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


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


class EpisodicMemoryCard(BaseModel):
    """Layer 2: Hybrid-RAG episodic memory card with mandatory eventDate and verbatim evidence."""

    id: str
    persona_id: str
    event_date: str = Field(description="Real occurrence date (YYYY-MM-DD or YYYY-MM) to prevent stale stance override.")
    topic: list[str] = Field(min_length=1)
    stance_summary: str
    evidence: str = Field(description="Exact verbatim quote from the persona, verified against cleaned source text.")
    source: str
    event_group: str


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


class EvalItem(BaseModel):
    """Layer 3: Leakage-free train/holdout QA item for gradient-free calibration loop."""

    id: str
    persona_id: str
    split: Literal["train", "holdout"]
    event_date: str | None = None
    event_group: str
    question: str
    ground_truth: str
    is_boundary_negative: bool = Field(
        default=False,
        description="True if testing whether the twin properly admits ignorance outside its knowledge boundary.",
    )
    rubric_focus: list[Literal["stance", "decision", "evaluation", "style_boundary"]] = Field(
        default_factory=lambda: ["stance", "decision", "evaluation", "style_boundary"]
    )
