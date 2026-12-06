"""CLI orchestrator for discovering, ranking, recording, and rendering weekly AI research."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

from ai_research_weekly.gemini_agent import DEFAULT_MODEL, GeminiResearchAgent
from ai_research_weekly.models import WeeklyIssue
from ai_research_weekly.newsletter import write_newsletter_html
from ai_research_weekly.ranker import (
    build_ranked_papers,
    deduplicate_candidates,
    select_top_papers,
)
from ai_research_weekly.storage import ResearchStore


def run_pipeline(
    *,
    agent: GeminiResearchAgent,
    store: ResearchStore,
    output_dir: str | Path,
    reference_date: date | None = None,
    window_days: int = 7,
    top_k: int = 5,
    candidates_per_track: int = 8,
    min_per_track: int = 2,
    verbose: bool = True,
) -> WeeklyIssue:
    """Run the full weekly discovery -> dedupe -> rank -> HTML -> record pipeline."""
    ref_date = reference_date or date.today()
    run_date_str = ref_date.isoformat()

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    log(f"[1/5] Scanning Weekly Trend Radar ({window_days}-day window ending {run_date_str})...")
    trend_radar, radar_urls = agent.scan_trend_radar(
        reference_date=ref_date,
        window_days=window_days,
    )
    log(
        f"      Found {len(trend_radar.harness_themes)} harness themes and "
        f"{len(trend_radar.autoregressive_themes)} autoregressive themes."
    )

    log("[2/5] Discovering recent papers via Google Search grounding...")
    harness_papers, harness_urls = agent.discover_papers(
        track="harness",
        trend_radar=trend_radar,
        reference_date=ref_date,
        window_days=window_days,
        target_count=candidates_per_track,
    )
    ar_papers, ar_urls = agent.discover_papers(
        track="autoregressive",
        trend_radar=trend_radar,
        reference_date=ref_date,
        window_days=window_days,
        target_count=candidates_per_track,
    )
    raw_candidates = [*harness_papers, *ar_papers]
    previously_featured = store.get_featured_paper_ids()
    candidates = deduplicate_candidates(raw_candidates, previously_featured_ids=previously_featured)
    log(
        f"      Discovered {len(raw_candidates)} raw candidates "
        f"({len(harness_papers)} harness, {len(ar_papers)} autoregressive); "
        f"{len(candidates)} eligible after dedupe/history filter."
    )

    if not candidates:
        raise RuntimeError(
            "No eligible candidate papers were found after deduplication. "
            "Try increasing --days or checking search results."
        )

    log("[3/5] Scoring candidate pool (Option A single-batch rubric + deterministic recency)...")
    scoring_batch = agent.score_candidates(candidates=candidates, trend_radar=trend_radar)
    ranked_pool = build_ranked_papers(
        candidates=candidates,
        rubric_scores=scoring_batch.scores,
        reference_date=ref_date,
    )
    top_papers, runners_up = select_top_papers(
        ranked_pool,
        top_k=top_k,
        min_per_track=min_per_track,
        featured_week=run_date_str,
    )

    grounding_urls = list(dict.fromkeys([*radar_urls, *harness_urls, *ar_urls]))
    issue = WeeklyIssue(
        run_date=run_date_str,
        window_days=window_days,
        model=agent.model,
        trend_radar=trend_radar,
        top_papers=top_papers,
        runners_up=runners_up,
        grounding_urls=grounding_urls,
    )

    log("[4/5] Generating weekly HTML newsletter...")
    html_path = write_newsletter_html(issue, output_dir=output_dir)
    issue = issue.model_copy(update={"newsletter_path": str(html_path)})

    log(f"[5/5] Recording papers, authors, and topics to {store.path}...")
    store.record_issue(issue)

    if verbose:
        print(f"\nTop {len(issue.top_papers)} Papers for {issue.run_date}:")
        for entry in issue.top_papers:
            p = entry.paper
            print(
                f"  #{entry.rank} [{p.track:14s}] ({entry.score.total_score:5.1f}/100) "
                f"{p.title} — {p.url}"
            )
        print(f"\nNewsletter written to: {html_path}")
        print(f"Research log updated:  {store.path}")

    return issue


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-research-weekly",
        description=(
            "Minimal Gemini + Google Search agent that discovers, ranks, records, "
            "and renders a weekly Top-5 AI research HTML newsletter."
        ),
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Lookback window in days (default: 7).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top papers to feature in the newsletter (default: 5).",
    )
    parser.add_argument(
        "--candidates-per-track",
        type=int,
        default=8,
        help="Target candidate papers to discover per track (default: 8).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
        help=f"Gemini model name (default: {DEFAULT_MODEL} or GEMINI_MODEL env var).",
    )
    parser.add_argument(
        "--date",
        type=str,
        default="",
        help="Reference date in YYYY-MM-DD format (default: today).",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/papers.json",
        help="JSON path for recording papers, authors, and topics (default: data/papers.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="newsletters",
        help="Output directory for generated HTML newsletters (default: newsletters).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress logs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print(
            "Error: GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable is not set.\n"
            "Export your key first, e.g.:\n"
            "  export GEMINI_API_KEY='your-key-here'",
            file=sys.stderr,
        )
        return 1

    ref_date = date.fromisoformat(args.date) if args.date else date.today()
    agent = GeminiResearchAgent(model=args.model)
    store = ResearchStore(args.data_path)

    run_pipeline(
        agent=agent,
        store=store,
        output_dir=args.output_dir,
        reference_date=ref_date,
        window_days=args.days,
        top_k=args.top_k,
        candidates_per_track=args.candidates_per_track,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
