"""Lightweight JSON persistence for papers, authors, topics, and weekly run history."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ai_research_weekly.models import RankedPaper, WeeklyIssue


class ResearchStore:
    """Stores discovered papers plus aggregated author and topic indexes in JSON."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> dict[str, Any]:
        """Load the JSON store from disk, or return an empty initialized structure."""
        if not self.path.exists():
            return {
                "updated_at": "",
                "runs": [],
                "papers": {},
                "authors_index": {},
                "topics_index": {},
            }
        with self.path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("runs", [])
        data.setdefault("papers", {})
        data.setdefault("authors_index", {})
        data.setdefault("topics_index", {})
        return data

    def get_featured_paper_ids(self) -> set[str]:
        """Return paper IDs already featured in a prior newsletter to prevent repeats."""
        data = self.load()
        return {
            pid
            for pid, record in data["papers"].items()
            if record.get("selected") or record.get("featured_week")
        }

    def record_issue(self, issue: WeeklyIssue) -> dict[str, Any]:
        """Persist all ranked papers (winners + runners-up), update author/topic indexes, and log run."""
        data = self.load()
        papers_map: dict[str, Any] = data["papers"]

        all_ranked: list[RankedPaper] = [*issue.top_papers, *issue.runners_up]
        for entry in all_ranked:
            existing = papers_map.get(entry.paper_id)
            record = entry.model_dump(mode="json")
            if existing and existing.get("first_seen_date"):
                record["first_seen_date"] = existing["first_seen_date"]
            if existing and existing.get("featured_week") and not record.get("featured_week"):
                record["featured_week"] = existing["featured_week"]
            papers_map[entry.paper_id] = record

        data["authors_index"] = self._rebuild_authors_index(papers_map)
        data["topics_index"] = self._rebuild_topics_index(papers_map)
        data["updated_at"] = issue.run_date
        data["runs"].append(
            {
                "run_date": issue.run_date,
                "window_days": issue.window_days,
                "model": issue.model,
                "selected_paper_ids": [p.paper_id for p in issue.top_papers],
                "candidate_count": len(all_ranked),
                "harness_themes": [t.name for t in issue.trend_radar.harness_themes],
                "autoregressive_themes": [t.name for t in issue.trend_radar.autoregressive_themes],
                "newsletter_path": issue.newsletter_path,
            }
        )

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        return data

    @staticmethod
    def _rebuild_authors_index(papers_map: dict[str, Any]) -> dict[str, Any]:
        """Build a clean author -> papers/topics index sorted by count descending."""
        raw: dict[str, dict[str, Any]] = {}
        for paper_id, entry in papers_map.items():
            paper = entry.get("paper", {})
            topics = paper.get("topics", [])
            for author in paper.get("authors", []):
                clean = author.strip()
                if not clean:
                    continue
                bucket = raw.setdefault(clean, {"paper_ids": set(), "topics": set()})
                bucket["paper_ids"].add(paper_id)
                for topic in topics:
                    if topic.strip():
                        bucket["topics"].add(topic.strip())

        sorted_items = sorted(
            raw.items(),
            key=lambda kv: (-len(kv[1]["paper_ids"]), kv[0].lower()),
        )
        return {
            author: {
                "count": len(info["paper_ids"]),
                "paper_ids": sorted(info["paper_ids"]),
                "topics": sorted(info["topics"]),
            }
            for author, info in sorted_items
        }

    @staticmethod
    def _rebuild_topics_index(papers_map: dict[str, Any]) -> dict[str, Any]:
        """Build a clean topic -> papers/tracks index sorted by count descending."""
        raw: dict[str, dict[str, Any]] = {}
        for paper_id, entry in papers_map.items():
            paper = entry.get("paper", {})
            track = paper.get("track", "")
            for topic in paper.get("topics", []):
                clean = topic.strip().lower()
                if not clean:
                    continue
                bucket = raw.setdefault(clean, {"paper_ids": set(), "tracks": set()})
                bucket["paper_ids"].add(paper_id)
                if track:
                    bucket["tracks"].add(track)

        sorted_items = sorted(
            raw.items(),
            key=lambda kv: (-len(kv[1]["paper_ids"]), kv[0]),
        )
        return {
            topic: {
                "count": len(info["paper_ids"]),
                "tracks": sorted(info["tracks"]),
                "paper_ids": sorted(info["paper_ids"]),
            }
            for topic, info in sorted_items
        }
