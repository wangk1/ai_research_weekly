"""Data models for trends, papers, rubric scores, storage, and newsletter rendering."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Track = Literal["harness", "autoregressive"]


class TrendTheme(BaseModel):
    """A trending sub-topic detected during the weekly trend radar scan."""

    name: str = Field(description="Short name of the trending sub-topic (3-7 words).")
    track: Track = Field(description="Which research track this trend belongs to.")
    why_hot: str = Field(
        description="1-2 sentence explanation of why this theme is getting attention this week."
    )
    example_signals: list[str] = Field(
        default_factory=list,
        description="Concrete sources or discussions observed (e.g., HF Daily Papers, HN, GitHub).",
    )


class TrendRadar(BaseModel):
    """This week's discovered hot themes across both tracks."""

    harness_themes: list[TrendTheme] = Field(
        description="Top 3-5 trending sub-topics in AI/LLM agent harnesses and scaffolding."
    )
    autoregressive_themes: list[TrendTheme] = Field(
        description="Top 3-5 trending sub-topics in autoregressive models."
    )


class CandidatePaper(BaseModel):
    """A candidate research paper discovered via Google Search grounding."""

    title: str = Field(description="Exact paper or technical report title.")
    url: str = Field(description="Primary verifiable URL (arXiv, Hugging Face, lab blog, or PDF).")
    code_url: str = Field(
        default="",
        description="Official GitHub or project page URL if available, otherwise empty string.",
    )
    arxiv_id: str = Field(
        default="",
        description="arXiv identifier (e.g. '2612.01234') if applicable, otherwise empty string.",
    )
    authors: list[str] = Field(
        default_factory=list,
        description="List of paper authors (at least the primary authors if there are many).",
    )
    affiliation: str = Field(
        default="",
        description="Primary lab, university, or company if identifiable, otherwise empty string.",
    )
    published_date: str = Field(
        default="",
        description="Publication or release date in YYYY-MM-DD format if known, otherwise empty string.",
    )
    track: Track = Field(
        description="Primary track: 'harness' (agent harnesses/scaffolding/evals) or 'autoregressive' (AR models)."
    )
    topics: list[str] = Field(
        default_factory=list,
        description="3-5 concise topic tags (e.g., 'agent harness', 'speculative decoding', 'evals').",
    )
    sub_topic: str = Field(
        default="",
        description="Single narrow sub-topic label used for diversity/anti-redundancy grouping.",
    )
    summary: str = Field(
        description="Concise 2-3 sentence technical summary of the contribution and key result."
    )
    buzz_evidence: list[str] = Field(
        default_factory=list,
        description="Observed web/community signals (e.g., 'Featured on HF Daily Papers', 'Active GitHub repo', 'HN thread').",
    )


class CandidatePaperBatch(BaseModel):
    """Batch of candidate papers returned from a discovery search pass."""

    papers: list[CandidatePaper] = Field(
        description="Recent candidate research papers found via Google Search."
    )


class PaperRubricScore(BaseModel):
    """LLM rubric assessment for a single candidate paper (Option A single-batch scoring)."""

    candidate_index: int = Field(
        description="Zero-based index matching the candidate paper in the input list."
    )
    momentum: int = Field(
        ge=1,
        le=5,
        description="1-5 score for alignment with this week's hottest sub-themes.",
    )
    momentum_reason: str = Field(
        description="1 sentence justifying the momentum score with reference to the Weekly Trend Radar."
    )
    buzz: int = Field(
        ge=1,
        le=5,
        description="1-5 score for cross-source web and community pickup.",
    )
    buzz_reason: str = Field(
        description="1 sentence citing the observed community/web buzz evidence."
    )
    novelty: int = Field(
        ge=1,
        le=5,
        description="1-5 score for technical novelty, practical utility, or open-source impact.",
    )
    novelty_reason: str = Field(
        description="1 sentence explaining the concrete technical/practical impact."
    )
    why_trending: str = Field(
        description="Punchy 1-2 sentence newsletter blurb explaining why readers should care this week."
    )


class RubricScoringBatch(BaseModel):
    """Structured batch of rubric scores for all candidate papers in the pool."""

    scores: list[PaperRubricScore] = Field(
        description="Rubric score entry for every candidate paper in the provided pool."
    )


class ScoreBreakdown(BaseModel):
    """Complete auditable score breakdown for a ranked paper."""

    momentum: int = Field(ge=1, le=5)
    buzz: int = Field(ge=1, le=5)
    novelty: int = Field(ge=1, le=5)
    recency: int = Field(ge=0, le=5)
    total_score: float = Field(ge=0.0, le=100.0)
    momentum_reason: str = ""
    buzz_reason: str = ""
    novelty_reason: str = ""
    recency_reason: str = ""


class RankedPaper(BaseModel):
    """A candidate paper enriched with canonical ID, scores, and selection metadata."""

    paper_id: str
    paper: CandidatePaper
    score: ScoreBreakdown
    why_trending: str = ""
    selected: bool = False
    rank: int | None = None
    first_seen_date: str = ""
    featured_week: str = ""


class WeeklyIssue(BaseModel):
    """Complete output of a single weekly newsletter run."""

    run_date: str
    window_days: int
    model: str
    trend_radar: TrendRadar
    top_papers: list[RankedPaper]
    runners_up: list[RankedPaper] = Field(default_factory=list)
    grounding_urls: list[str] = Field(default_factory=list)
    newsletter_path: str = ""
