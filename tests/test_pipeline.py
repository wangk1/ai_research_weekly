"""Unit tests for ranking, deduplication, author/topic storage, HTML generation, and CLI pipeline."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from ai_research_weekly.cli import run_pipeline
from ai_research_weekly.models import (
    CandidatePaper,
    PaperRubricScore,
    RubricScoringBatch,
    Track,
    TrendRadar,
    TrendTheme,
)
from ai_research_weekly.ranker import (
    build_ranked_papers,
    compute_recency_score,
    compute_total_score,
    deduplicate_candidates,
    make_paper_id,
    select_top_papers,
)
from ai_research_weekly.storage import ResearchStore


def _sample_radar() -> TrendRadar:
    return TrendRadar(
        harness_themes=[
            TrendTheme(
                name="Sandboxed Coding Agent Loops",
                track="harness",
                why_hot="Multiple open-source harnesses improved multi-hour repo reliability.",
                example_signals=["Hacker News", "GitHub Trending"],
            ),
            TrendTheme(
                name="Anti-Contamination Eval Harnesses",
                track="harness",
                why_hot="Growing focus on live, dynamically verified agent benchmarks.",
                example_signals=["Hugging Face Daily Papers"],
            ),
        ],
        autoregressive_themes=[
            TrendTheme(
                name="Parallel Speculative AR Decoding",
                track="autoregressive",
                why_hot="Major latency reductions for long-horizon reasoning traces.",
                example_signals=["HF Daily Papers", "r/LocalLLaMA"],
            ),
            TrendTheme(
                name="Visual Autoregressive Generation",
                track="autoregressive",
                why_hot="Next-scale discrete AR models rivaling diffusion quality.",
                example_signals=["arXiv", "GitHub"],
            ),
        ],
    )


def _make_paper(
    *,
    title: str,
    url: str,
    track: Track,
    authors: list[str],
    topics: list[str],
    sub_topic: str,
    affiliation: str = "OpenLab",
    published_date: str = "2026-12-05",
    arxiv_id: str = "",
    code_url: str = "",
) -> CandidatePaper:
    return CandidatePaper(
        title=title,
        url=url,
        code_url=code_url,
        arxiv_id=arxiv_id,
        authors=authors,
        affiliation=affiliation,
        published_date=published_date,
        track=track,
        topics=topics,
        sub_topic=sub_topic,
        summary=f"Summary of {title} introducing concrete improvements.",
        buzz_evidence=["Featured on HF Daily Papers", "Discussed on HN"],
    )


def test_recency_and_weighted_score() -> None:
    ref = date(2026, 12, 6)
    assert compute_recency_score("2026-12-05", ref)[0] == 5
    assert compute_recency_score("2026-12-01", ref)[0] == 4
    assert compute_recency_score("2026-11-26", ref)[0] == 2
    assert compute_recency_score("2026-11-15", ref)[0] == 1
    assert compute_recency_score("2026-10-01", ref)[0] == 0
    assert compute_recency_score("", ref)[0] == 2

    assert compute_total_score(5, 5, 5, 5) == 100.0
    assert compute_total_score(4, 3, 5, 4) == 79.0


def test_deduplication_and_previously_featured_filter() -> None:
    p1 = _make_paper(
        title="HarnessBench",
        url="https://arxiv.org/abs/2612.00001v1",
        track="harness",
        authors=["Alice"],
        topics=["agent harness"],
        sub_topic="evals",
    )
    p1_richer = _make_paper(
        title="HarnessBench",
        url="https://arxiv.org/abs/2612.00001v2",
        track="harness",
        authors=["Alice", "Bob"],
        topics=["agent harness", "evals"],
        sub_topic="evals",
        code_url="https://github.com/example/harnessbench",
    )
    p_old = _make_paper(
        title="Already Sent Paper",
        url="https://arxiv.org/abs/2611.99999",
        track="autoregressive",
        authors=["Carol"],
        topics=["autoregressive"],
        sub_topic="decoding",
    )
    p_bad_url = _make_paper(
        title="No Valid Link",
        url="javascript:alert(1)",
        track="harness",
        authors=["Mallory"],
        topics=["harness"],
        sub_topic="evals",
    )

    assert make_paper_id(p1) == "arxiv:2612.00001"
    assert make_paper_id(p1_richer) == "arxiv:2612.00001"

    filtered = deduplicate_candidates(
        [p1, p1_richer, p_old, p_bad_url],
        previously_featured_ids={"arxiv:2611.99999"},
    )
    assert len(filtered) == 1
    assert filtered[0].code_url == "https://github.com/example/harnessbench"


def test_balanced_top_5_selection_and_anti_redundancy() -> None:
    ref = date(2026, 12, 6)
    candidates = [
        # 4 very high scoring AR papers (3 sharing the same sub-topic)
        _make_paper(
            title="AR Fast Decode 1",
            url="https://arxiv.org/abs/2612.10001",
            track="autoregressive",
            authors=["A1"],
            topics=["speculative decoding"],
            sub_topic="speculative-decoding",
            affiliation="LabA",
        ),
        _make_paper(
            title="AR Fast Decode 2",
            url="https://arxiv.org/abs/2612.10002",
            track="autoregressive",
            authors=["A2"],
            topics=["speculative decoding"],
            sub_topic="speculative-decoding",
            affiliation="LabB",
        ),
        _make_paper(
            title="AR Fast Decode 3",
            url="https://arxiv.org/abs/2612.10003",
            track="autoregressive",
            authors=["A3"],
            topics=["speculative decoding"],
            sub_topic="speculative-decoding",
            affiliation="LabC",
        ),
        _make_paper(
            title="Visual AR Next-Scale",
            url="https://arxiv.org/abs/2612.10004",
            track="autoregressive",
            authors=["A4"],
            topics=["visual autoregressive"],
            sub_topic="visual-ar",
            affiliation="LabD",
        ),
        # 2 harness papers with slightly lower raw scores -> must still get 2 slots!
        _make_paper(
            title="SandboxLoop Harness",
            url="https://arxiv.org/abs/2612.20001",
            track="harness",
            authors=["H1"],
            topics=["agent harness", "sandbox"],
            sub_topic="coding-sandbox",
            affiliation="LabE",
        ),
        _make_paper(
            title="ContextCompactor",
            url="https://arxiv.org/abs/2612.20002",
            track="harness",
            authors=["H2"],
            topics=["agent harness", "memory"],
            sub_topic="context-compaction",
            affiliation="LabF",
        ),
    ]

    rubrics = [
        PaperRubricScore(
            candidate_index=0,
            momentum=5,
            momentum_reason="Top trend",
            buzz=5,
            buzz_reason="HF + HN + GitHub",
            novelty=5,
            novelty_reason="3x speedup",
            why_trending="Breakthrough AR decoding.",
        ),
        PaperRubricScore(
            candidate_index=1,
            momentum=5,
            momentum_reason="Top trend",
            buzz=5,
            buzz_reason="HF + Reddit",
            novelty=4,
            novelty_reason="Strong tree draft",
            why_trending="Fast speculative decoding.",
        ),
        PaperRubricScore(
            candidate_index=2,
            momentum=5,
            momentum_reason="Top trend",
            buzz=4,
            buzz_reason="HF Daily",
            novelty=4,
            novelty_reason="Nice refinement",
            why_trending="Third speculative decoding paper.",
        ),
        PaperRubricScore(
            candidate_index=3,
            momentum=4,
            momentum_reason="Visual AR wave",
            buzz=4,
            buzz_reason="Blog + GitHub",
            novelty=4,
            novelty_reason="Beats diffusion",
            why_trending="Visual AR milestone.",
        ),
        PaperRubricScore(
            candidate_index=4,
            momentum=4,
            momentum_reason="Hot harness trend",
            buzz=3,
            buzz_reason="GitHub trending",
            novelty=4,
            novelty_reason="Open harness",
            why_trending="Clean sandbox harness.",
        ),
        PaperRubricScore(
            candidate_index=5,
            momentum=3,
            momentum_reason="Context theme",
            buzz=3,
            buzz_reason="HN thread",
            novelty=3,
            novelty_reason="Useful compaction",
            why_trending="Helps long-running agents.",
        ),
    ]

    ranked = build_ranked_papers(candidates, rubrics, ref)
    top5, runners_up = select_top_papers(ranked, top_k=5, min_per_track=2, featured_week="2026-12-06")

    assert len(top5) == 5
    assert len(runners_up) == 1
    assert sum(1 for p in top5 if p.paper.track == "harness") == 2
    assert sum(1 for p in top5 if p.paper.track == "autoregressive") == 3
    # AR Fast Decode 3 should be held back by max_per_subtopic=2 in favor of Visual AR Next-Scale!
    selected_titles = {p.paper.title for p in top5}
    assert "Visual AR Next-Scale" in selected_titles
    assert "AR Fast Decode 3" not in selected_titles
    assert [p.rank for p in top5] == [1, 2, 3, 4, 5]


class _FakeGeminiAgent:
    model = "gemini-4-hydrogen"

    def scan_trend_radar(self, reference_date: date, window_days: int = 7):
        return _sample_radar(), ["https://huggingface.co/papers"]

    def discover_papers(self, *, track: Track, trend_radar: TrendRadar, reference_date: date, window_days: int = 7, target_count: int = 8):
        if track == "harness":
            papers = [
                _make_paper(
                    title="SafeBox: Deterministic Agent Harness <v2>",
                    url="https://arxiv.org/abs/2612.30001",
                    code_url="https://github.com/example/safebox",
                    track="harness",
                    authors=["Jane Doe", "Sam Lee"],
                    topics=["agent harness", "sandboxing"],
                    sub_topic="sandboxing",
                    affiliation="Lab1",
                ),
                _make_paper(
                    title="EvalGuard: Live Agent Evaluation Harness",
                    url="https://arxiv.org/abs/2612.30002",
                    track="harness",
                    authors=["Jane Doe", "Alex Kim"],
                    topics=["agent harness", "evaluation"],
                    sub_topic="eval-harness",
                    affiliation="Lab2",
                ),
                _make_paper(
                    title="MemoryFold for Coding Agents",
                    url="https://arxiv.org/abs/2612.30003",
                    track="harness",
                    authors=["Pat Chen"],
                    topics=["context management", "coding agents"],
                    sub_topic="context-compaction",
                    affiliation="Lab3",
                ),
            ]
            return papers, ["https://arxiv.org/abs/2612.30001"]

        papers = [
            _make_paper(
                title="ParaAR: Parallel Autoregressive Decoding",
                url="https://arxiv.org/abs/2612.40001",
                code_url="https://github.com/example/para-ar",
                track="autoregressive",
                authors=["Chris Park", "Dana Wu"],
                topics=["autoregressive", "speculative decoding"],
                sub_topic="parallel-decoding",
                affiliation="Lab4",
            ),
            _make_paper(
                title="ScaleVAR: Next-Scale Visual Autoregression",
                url="https://arxiv.org/abs/2612.40002",
                track="autoregressive",
                authors=["Morgan Patel"],
                topics=["autoregressive", "visual generation"],
                sub_topic="visual-ar",
                affiliation="Lab5",
            ),
            _make_paper(
                title="HybAR: Hybrid Linear-Attention AR Models",
                url="https://arxiv.org/abs/2612.40003",
                track="autoregressive",
                authors=["Taylor Lin"],
                topics=["autoregressive", "hybrid attention"],
                sub_topic="hybrid-ar",
                affiliation="Lab6",
            ),
        ]
        return papers, ["https://arxiv.org/abs/2612.40001"]

    def score_candidates(self, candidates: list[CandidatePaper], trend_radar: TrendRadar) -> RubricScoringBatch:
        scores = []
        for idx, paper in enumerate(candidates):
            base = 5 - (idx % 3)
            scores.append(
                PaperRubricScore(
                    candidate_index=idx,
                    momentum=base,
                    momentum_reason=f"Aligns with {paper.sub_topic}.",
                    buzz=max(2, base),
                    buzz_reason="Picked up on HF Daily Papers and GitHub.",
                    novelty=max(3, base),
                    novelty_reason="Concrete open-source artifacts and strong gains.",
                    why_trending=f"{paper.title} is gaining traction this week.",
                )
            )
        return RubricScoringBatch(scores=scores)


def test_end_to_end_pipeline_generates_html_and_records_authors_topics(tmp_path: Path) -> None:
    store_path = tmp_path / "data" / "papers.json"
    out_dir = tmp_path / "newsletters"
    store = ResearchStore(store_path)

    issue = run_pipeline(
        agent=_FakeGeminiAgent(),  # type: ignore[arg-type]
        store=store,
        output_dir=out_dir,
        reference_date=date(2026, 12, 6),
        window_days=7,
        top_k=5,
        verbose=False,
    )

    html_file = out_dir / "2026-12-06.html"
    assert html_file.exists()
    assert issue.newsletter_path == str(html_file)
    assert len(issue.top_papers) == 5
    assert len(issue.runners_up) == 1

    html_text = html_file.read_text(encoding="utf-8")
    # Escaped title (no raw HTML injection)
    assert "SafeBox: Deterministic Agent Harness &lt;v2&gt;" in html_text
    assert "This Week's Trend Radar" in html_text
    assert "Runners-Up" in html_text
    assert "Recorded Topics &amp; Authors Snapshot" in html_text

    # Verify storage recorded papers, authors_index, and topics_index
    saved = json.loads(store_path.read_text(encoding="utf-8"))
    assert len(saved["runs"]) == 1
    assert len(saved["papers"]) == 6
    assert saved["authors_index"]["Jane Doe"]["count"] == 2
    assert "agent harness" in saved["topics_index"]
    assert "autoregressive" in saved["topics_index"]

    # Featured IDs are remembered for future deduplication
    featured_ids = store.get_featured_paper_ids()
    assert len(featured_ids) == 5
