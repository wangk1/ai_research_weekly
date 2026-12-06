"""Deterministic deduplication, recency scoring, weighted ranking, and balanced Top-5 selection."""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from urllib.parse import urlparse

from ai_research_weekly.models import (
    CandidatePaper,
    PaperRubricScore,
    RankedPaper,
    ScoreBreakdown,
)

# Transparent, auditable trendiness weights (sum to 1.0)
WEIGHT_MOMENTUM = 0.35
WEIGHT_BUZZ = 0.30
WEIGHT_NOVELTY = 0.25
WEIGHT_RECENCY = 0.10

_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(?:v\d+)?")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def is_valid_url(url: str) -> bool:
    """Return True if URL is a valid http(s) URL with a network host."""
    if not url:
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def extract_arxiv_id(paper: CandidatePaper) -> str:
    """Extract a canonical arXiv ID (without version suffix) if present."""
    for candidate in (paper.arxiv_id, paper.url):
        if not candidate:
            continue
        match = _ARXIV_ID_RE.search(candidate)
        if match:
            return match.group(1)
    return ""


def normalize_text(text: str) -> str:
    """Normalize text for deduplication and grouping."""
    return _NON_ALNUM_RE.sub(" ", text.lower()).strip()


def make_paper_id(paper: CandidatePaper) -> str:
    """Derive a stable canonical identifier for deduplication across weeks."""
    arxiv_id = extract_arxiv_id(paper)
    if arxiv_id:
        return f"arxiv:{arxiv_id}"
    slug = _NON_ALNUM_RE.sub("-", paper.title.lower()).strip("-")
    return f"title:{slug[:80]}"


def compute_recency_score(published_date: str, reference_date: date) -> tuple[int, str]:
    """Deterministically score freshness on a 0-5 scale relative to reference_date."""
    raw = (published_date or "").strip()
    if not raw:
        return 2, "Publication date unspecified; assigned neutral-low freshness (2/5)."
    try:
        pub = date.fromisoformat(raw[:10])
    except ValueError:
        return 2, f"Unparseable publication date '{raw}'; assigned neutral-low freshness (2/5)."

    age_days = (reference_date - pub).days
    if age_days < 0:
        return 5, f"Published {pub.isoformat()} (latest release)."
    if age_days <= 3:
        return 5, f"Published {age_days} day(s) ago ({pub.isoformat()})."
    if age_days <= 7:
        return 4, f"Published {age_days} days ago ({pub.isoformat()})."
    if age_days <= 14:
        return 2, f"Published {age_days} days ago ({pub.isoformat()})."
    if age_days <= 30:
        return 1, f"Published {age_days} days ago ({pub.isoformat()})."
    return 0, f"Published {age_days} days ago ({pub.isoformat()}); older than 30 days."


def compute_total_score(momentum: int, buzz: int, novelty: int, recency: int) -> float:
    """Compute weighted trendiness score on a 0-100 scale."""
    weighted = (
        WEIGHT_MOMENTUM * momentum
        + WEIGHT_BUZZ * buzz
        + WEIGHT_NOVELTY * novelty
        + WEIGHT_RECENCY * recency
    )
    return round(20.0 * weighted, 1)


def _metadata_richness(paper: CandidatePaper) -> int:
    """Heuristic score to keep the richer record when duplicates appear in the same run."""
    return (
        len(paper.buzz_evidence) * 3
        + len(paper.authors)
        + len(paper.topics)
        + (2 if paper.code_url else 0)
        + (1 if paper.published_date else 0)
    )


def deduplicate_candidates(
    candidates: list[CandidatePaper],
    previously_featured_ids: set[str] | None = None,
) -> list[CandidatePaper]:
    """Filter invalid URLs, exclude previously featured papers, and deduplicate the pool."""
    excluded = previously_featured_ids or set()
    by_id: dict[str, CandidatePaper] = {}
    order: list[str] = []

    for paper in candidates:
        if not is_valid_url(paper.url):
            continue
        paper_id = make_paper_id(paper)
        if paper_id in excluded:
            continue
        if paper_id not in by_id:
            by_id[paper_id] = paper
            order.append(paper_id)
        elif _metadata_richness(paper) > _metadata_richness(by_id[paper_id]):
            by_id[paper_id] = paper

    return [by_id[pid] for pid in order]


def build_ranked_papers(
    candidates: list[CandidatePaper],
    rubric_scores: list[PaperRubricScore],
    reference_date: date,
) -> list[RankedPaper]:
    """Combine candidate papers, LLM rubric scores, and deterministic recency into RankedPapers."""
    score_by_index = {entry.candidate_index: entry for entry in rubric_scores}
    ranked: list[RankedPaper] = []

    for idx, paper in enumerate(candidates):
        rubric = score_by_index.get(idx)
        if rubric is None:
            continue

        recency, recency_reason = compute_recency_score(paper.published_date, reference_date)
        total = compute_total_score(
            momentum=rubric.momentum,
            buzz=rubric.buzz,
            novelty=rubric.novelty,
            recency=recency,
        )
        breakdown = ScoreBreakdown(
            momentum=rubric.momentum,
            buzz=rubric.buzz,
            novelty=rubric.novelty,
            recency=recency,
            total_score=total,
            momentum_reason=rubric.momentum_reason,
            buzz_reason=rubric.buzz_reason,
            novelty_reason=rubric.novelty_reason,
            recency_reason=recency_reason,
        )
        ranked.append(
            RankedPaper(
                paper_id=make_paper_id(paper),
                paper=paper,
                score=breakdown,
                why_trending=rubric.why_trending,
                first_seen_date=reference_date.isoformat(),
            )
        )

    ranked.sort(
        key=lambda item: (
            item.score.total_score,
            item.score.buzz,
            item.score.momentum,
            item.score.recency,
            item.paper.title.lower(),
        ),
        reverse=True,
    )
    return ranked


def select_top_papers(
    ranked_papers: list[RankedPaper],
    top_k: int = 5,
    min_per_track: int = 2,
    max_per_subtopic: int = 2,
    max_per_affiliation: int = 2,
    featured_week: str = "",
) -> tuple[list[RankedPaper], list[RankedPaper]]:
    """Select balanced Top-K papers enforcing track mix and anti-redundancy caps.

    Strategy:
    1. Reserve up to `min_per_track` slots for 'harness' and 'autoregressive' each
       (respecting sub-topic and affiliation caps).
    2. Fill remaining slots up to `top_k` with the highest-scoring remaining papers
       that satisfy the diversity caps.
    3. If strict diversity caps leave fewer than `top_k` papers, relax the caps
       so we still deliver `min(top_k, len(ranked_papers))` papers.
    """
    if top_k <= 0 or not ranked_papers:
        return [], list(ranked_papers)

    selected_ids: set[str] = set()
    chosen: list[RankedPaper] = []
    subtopic_counts: Counter[str] = Counter()
    affiliation_counts: Counter[str] = Counter()

    def can_pick(item: RankedPaper, enforce_diversity: bool) -> bool:
        if item.paper_id in selected_ids:
            return False
        if not enforce_diversity:
            return True
        sub = normalize_text(item.paper.sub_topic)
        if sub and subtopic_counts[sub] >= max_per_subtopic:
            return False
        aff = normalize_text(item.paper.affiliation)
        if aff and affiliation_counts[aff] >= max_per_affiliation:
            return False
        return True

    def pick(item: RankedPaper) -> None:
        selected_ids.add(item.paper_id)
        chosen.append(item)
        sub = normalize_text(item.paper.sub_topic)
        if sub:
            subtopic_counts[sub] += 1
        aff = normalize_text(item.paper.affiliation)
        if aff:
            affiliation_counts[aff] += 1

    # Pass 1: Guarantee minimum representation per track (2 harness + 2 autoregressive)
    per_track_quota = min(min_per_track, top_k // 2) if top_k >= 2 else 0
    for track in ("harness", "autoregressive"):
        picked_for_track = 0
        for item in ranked_papers:
            if picked_for_track >= per_track_quota or len(chosen) >= top_k:
                break
            if item.paper.track == track and can_pick(item, enforce_diversity=True):
                pick(item)
                picked_for_track += 1

    # Pass 2: Fill remaining slots with highest-scoring papers honoring diversity caps
    for item in ranked_papers:
        if len(chosen) >= top_k:
            break
        if can_pick(item, enforce_diversity=True):
            pick(item)

    # Pass 3: Fallback relaxation if strict diversity prevented reaching top_k
    for item in ranked_papers:
        if len(chosen) >= top_k:
            break
        if can_pick(item, enforce_diversity=False):
            pick(item)

    # Final ordering by total score descending
    chosen.sort(
        key=lambda item: (
            item.score.total_score,
            item.score.buzz,
            item.score.momentum,
            item.score.recency,
        ),
        reverse=True,
    )

    final_top: list[RankedPaper] = []
    for rank_num, item in enumerate(chosen, start=1):
        final_top.append(
            item.model_copy(
                update={
                    "selected": True,
                    "rank": rank_num,
                    "featured_week": featured_week,
                }
            )
        )

    runners_up = [
        item.model_copy(update={"selected": False, "rank": None})
        for item in ranked_papers
        if item.paper_id not in selected_ids
    ]
    return final_top, runners_up
