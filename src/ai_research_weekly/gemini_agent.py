"""Gemini API agent using Interactions API + Google Search grounding + structured outputs."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any, TypeVar

from google import genai
from pydantic import BaseModel

from ai_research_weekly.models import (
    CandidatePaper,
    CandidatePaperBatch,
    RubricScoringBatch,
    Track,
    TrendRadar,
)

DEFAULT_MODEL = "gemini-4-hydrogen"

T = TypeVar("T", bound=BaseModel)


def _extract_grounding_urls(interaction: Any) -> list[str]:
    """Extract deduplicated url_citation URLs from an Interaction's steps."""
    urls: list[str] = []
    seen: set[str] = set()
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for block in getattr(step, "content", None) or []:
            if getattr(block, "type", None) != "text":
                continue
            for annotation in getattr(block, "annotations", None) or []:
                if getattr(annotation, "type", None) == "url_citation":
                    url = (getattr(annotation, "url", "") or "").strip()
                    if url and url not in seen:
                        seen.add(url)
                        urls.append(url)
    return urls


class GeminiResearchAgent:
    """Minimal Gemini agent for web-grounded paper discovery and batch rubric scoring."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        client: genai.Client | None = None,
    ) -> None:
        self.model = model
        self.client = client or genai.Client()

    def _call_structured(
        self,
        *,
        system_instruction: str,
        prompt: str,
        schema_cls: type[T],
        use_google_search: bool,
    ) -> tuple[T, list[str]]:
        """Execute an Interactions API call constrained to a Pydantic JSON schema."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "system_instruction": system_instruction,
            "input": prompt,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema_cls.model_json_schema(),
            },
        }
        if use_google_search:
            kwargs["tools"] = [{"type": "google_search"}]

        interaction = self.client.interactions.create(**kwargs)
        output_text = getattr(interaction, "output_text", None)
        if not output_text:
            raise RuntimeError(
                f"Gemini interaction returned empty output_text (status={getattr(interaction, 'status', 'unknown')})."
            )

        parsed = schema_cls.model_validate_json(output_text)
        citations = _extract_grounding_urls(interaction) if use_google_search else []
        return parsed, citations

    def scan_trend_radar(
        self,
        reference_date: date,
        window_days: int = 7,
    ) -> tuple[TrendRadar, list[str]]:
        """Step 1: Identify the hottest sub-themes this week across both tracks via Google Search."""
        start_date = (reference_date - timedelta(days=window_days)).isoformat()
        end_date = reference_date.isoformat()

        system_instruction = (
            "You are an AI research trend analyst. Use Google Search to check what the AI "
            "research community is actively discussing RIGHT NOW on Hugging Face Daily Papers, "
            "arXiv, Hacker News, Reddit (r/MachineLearning, r/LocalLLaMA), GitHub, and AI lab blogs. "
            "Only report themes supported by real search results from the requested date window."
        )
        prompt = f"""Scan AI research discussions between {start_date} and {end_date}.

Identify the top 3-5 TRENDING sub-themes for EACH of these two tracks:
1. `harness`: AI/LLM agent harnesses, scaffolding, tool-use & sandbox execution loops, context/memory management, agent evaluation harnesses, and coding-agent frameworks.
2. `autoregressive`: New developments in autoregressive models — including architectures, decoding/speculative/parallel AR decoding, visual/multimodal AR generation, hybrid attention/state-space AR models, and scaling/training breakthroughs.

For each theme, explain briefly why it is hot this week and list concrete sources/signals you found."""

        return self._call_structured(
            system_instruction=system_instruction,
            prompt=prompt,
            schema_cls=TrendRadar,
            use_google_search=True,
        )

    def discover_papers(
        self,
        *,
        track: Track,
        trend_radar: TrendRadar,
        reference_date: date,
        window_days: int = 7,
        target_count: int = 8,
    ) -> tuple[list[CandidatePaper], list[str]]:
        """Step 2: Use Google Search to discover recent candidate papers for a specific track."""
        start_date = (reference_date - timedelta(days=window_days)).isoformat()
        end_date = reference_date.isoformat()

        if track == "harness":
            track_desc = (
                "AI/LLM agent harnesses, agent scaffolding, tool-use/sandbox orchestration, "
                "context compaction/memory harnesses, coding-agent frameworks, and agent eval harnesses"
            )
            themes = trend_radar.harness_themes
        else:
            track_desc = (
                "new developments in autoregressive models (architectures, speculative/parallel "
                "decoding, visual/multimodal autoregressive generation, hybrid attention/SSM AR, "
                "long-context AR, and training/scaling advances)"
            )
            themes = trend_radar.autoregressive_themes

        themes_text = "\n".join(f"- {t.name}: {t.why_hot}" for t in themes) or "- General breakthroughs"

        system_instruction = (
            "You are an AI research scout. Use Google Search thoroughly to find real, verifiable "
            "recent research papers and technical reports. Never fabricate titles, authors, arXiv IDs, "
            "or URLs. Only include papers whose URLs you actually observed in search results."
        )
        prompt = f"""Find up to {target_count} of the most notable and talked-about research papers or technical reports published or trending between {start_date} and {end_date} for the `{track}` track.

Track focus: {track_desc}

This week's trending sub-themes to prioritize:
{themes_text}

Requirements for every paper:
- Set `track` to "{track}".
- Provide a verifiable primary `url` (prefer arXiv abstract URL like https://arxiv.org/abs/..., Hugging Face Papers URL, or official lab/paper page).
- Include `arxiv_id` if on arXiv, and `code_url` if an official GitHub/project page exists.
- Record real `authors` (list primary authors if there are many) and `affiliation` if identifiable.
- Record `published_date` in YYYY-MM-DD format.
- Include 3-5 concise `topics` tags and 1 narrow `sub_topic` label for grouping.
- List concrete `buzz_evidence` observed in search results (e.g., "Featured on Hugging Face Daily Papers", "Active Hacker News thread", "Official GitHub repo released", "Covered in AI newsletters/blogs")."""

        batch, citations = self._call_structured(
            system_instruction=system_instruction,
            prompt=prompt,
            schema_cls=CandidatePaperBatch,
            use_google_search=True,
        )
        # Ensure track field matches the requested track consistently
        normalized_papers = [
            paper.model_copy(update={"track": track}) for paper in batch.papers
        ]
        return normalized_papers, citations

    def score_candidates(
        self,
        candidates: list[CandidatePaper],
        trend_radar: TrendRadar,
    ) -> RubricScoringBatch:
        """Step 3 (Option A): Single-batch rubric scoring across the entire candidate pool."""
        if not candidates:
            return RubricScoringBatch(scores=[])

        pool_payload = [
            {
                "candidate_index": idx,
                "title": p.title,
                "track": p.track,
                "authors": p.authors[:8],
                "affiliation": p.affiliation,
                "published_date": p.published_date,
                "topics": p.topics,
                "sub_topic": p.sub_topic,
                "summary": p.summary,
                "buzz_evidence": p.buzz_evidence,
                "has_code_url": bool(p.code_url),
            }
            for idx, p in enumerate(candidates)
        ]

        system_instruction = (
            "You are a strict, calibrated AI research editor scoring candidate papers side-by-side "
            "for a weekly newsletter. Use the full 1-5 scale across the pool so stronger papers "
            "clearly separate from weaker ones. Ground every score in the provided evidence—never invent buzz."
        )
        prompt = f"""Evaluate EVERY candidate paper below against this week's Trend Radar and score each on 3 criteria (1-5 integer scale).

Weekly Trend Radar:
{json.dumps(trend_radar.model_dump(mode="json"), indent=2)}

Rubric (use the full 1-5 range relative to this pool):
1. `momentum` (Topic Momentum):
   - 5: Directly hits a top trending sub-theme from this week's Trend Radar with a clear angle.
   - 3: Adjacent to a trending theme or a solid evergreen area.
   - 1: Niche or off-trend topic with low current momentum.
2. `buzz` (Web & Community Buzz):
   - 5: Picked up across 3+ independent high-signal channels (e.g., HF Daily Papers + HN/Reddit + active GitHub repo or blog coverage).
   - 3: Mentioned in 1-2 community channels beyond arXiv.
   - 1: Bare arXiv posting with little/no visible community pickup yet.
3. `novelty` (Novelty & Practicality):
   - 5: Distinct new mechanism, reproducible open-source harness/code, or major benchmark jump practitioners can use immediately.
   - 3: Solid empirical study, eval suite, or meaningful refinement.
   - 1: Narrow incremental tweak without strong artifacts.

Candidate pool ({len(pool_payload)} papers):
{json.dumps(pool_payload, indent=2)}

Return one score object per candidate with its exact `candidate_index`, concise evidence-backed reasons, and a punchy 1-2 sentence `why_trending` newsletter blurb."""

        batch, _ = self._call_structured(
            system_instruction=system_instruction,
            prompt=prompt,
            schema_cls=RubricScoringBatch,
            use_google_search=False,
        )
        return batch
