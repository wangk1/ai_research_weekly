"""Self-contained responsive HTML newsletter renderer for weekly Top-5 AI research."""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from html import escape
from pathlib import Path
from urllib.parse import urlparse

from ai_research_weekly.models import RankedPaper, TrendTheme, WeeklyIssue


def _safe_href(url: str) -> str:
    """Allow only http/https links in rendered HTML."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return escape(url.strip(), quote=True)
    return "#"


def _format_authors(authors: list[str], max_display: int = 6) -> str:
    """Format author list concisely with 'et al.' for large collaborations."""
    clean = [a.strip() for a in authors if a.strip()]
    if not clean:
        return "Authors not listed"
    if len(clean) <= max_display:
        return ", ".join(clean)
    return f"{', '.join(clean[:max_display])} et al. (+{len(clean) - max_display})"


def _track_label(track: str) -> tuple[str, str]:
    """Return human-readable label and CSS modifier class for a track."""
    if track == "harness":
        return "Agent Harness", "track-harness"
    return "Autoregressive", "track-ar"


def _render_theme_items(themes: list[TrendTheme]) -> str:
    if not themes:
        return '<li class="theme-item"><span class="theme-name">No themes recorded</span></li>'
    items: list[str] = []
    for theme in themes:
        signals = ""
        if theme.example_signals:
            joined = ", ".join(escape(s) for s in theme.example_signals[:3])
            signals = f'<div class="theme-signals">Signals: {joined}</div>'
        items.append(
            f"""<li class="theme-item">
  <div class="theme-name">{escape(theme.name)}</div>
  <div class="theme-why">{escape(theme.why_hot)}</div>
  {signals}
</li>"""
        )
    return "\n".join(items)


def _render_paper_card(entry: RankedPaper) -> str:
    paper = entry.paper
    score = entry.score
    label, track_cls = _track_label(paper.track)
    rank_num = entry.rank or 0

    meta_parts: list[str] = [_format_authors(paper.authors)]
    if paper.affiliation:
        meta_parts.append(paper.affiliation)
    if paper.published_date:
        meta_parts.append(paper.published_date)
    meta_html = " &middot; ".join(escape(part) for part in meta_parts)

    topic_pills = "".join(
        f'<span class="topic-tag">{escape(topic)}</span>' for topic in paper.topics[:6]
    )

    code_link = ""
    if paper.code_url:
        code_link = (
            f' <a class="action-link secondary" href="{_safe_href(paper.code_url)}" '
            f'target="_blank" rel="noopener noreferrer">Code / Project &rarr;</a>'
        )

    buzz_html = ""
    if paper.buzz_evidence:
        buzz_items = "".join(f"<li>{escape(ev)}</li>" for ev in paper.buzz_evidence[:4])
        buzz_html = f'<ul class="buzz-list">{buzz_items}</ul>'

    return f"""<article class="paper-card">
  <div class="card-top">
    <div class="card-badges">
      <span class="rank-badge">#{rank_num}</span>
      <span class="track-pill {track_cls}">{escape(label)}</span>
    </div>
    <div class="score-pill" title="Weighted Trendiness Score (0-100)">
      <span class="score-value">{score.total_score:.1f}</span><span class="score-max">/100</span>
    </div>
  </div>

  <h2 class="paper-title">
    <a href="{_safe_href(paper.url)}" target="_blank" rel="noopener noreferrer">{escape(paper.title)}</a>
  </h2>

  <div class="paper-meta">{meta_html}</div>

  <div class="topic-row">{topic_pills}</div>

  <div class="why-trending">
    <strong>Why it's trending:</strong> {escape(entry.why_trending or score.momentum_reason)}
  </div>

  <p class="paper-summary">{escape(paper.summary)}</p>

  {buzz_html}

  <div class="score-grid">
    <div class="metric" title="{escape(score.momentum_reason, quote=True)}">
      <span class="metric-label">Momentum (35%)</span>
      <span class="metric-val">{score.momentum}/5</span>
    </div>
    <div class="metric" title="{escape(score.buzz_reason, quote=True)}">
      <span class="metric-label">Buzz (30%)</span>
      <span class="metric-val">{score.buzz}/5</span>
    </div>
    <div class="metric" title="{escape(score.novelty_reason, quote=True)}">
      <span class="metric-label">Novelty (25%)</span>
      <span class="metric-val">{score.novelty}/5</span>
    </div>
    <div class="metric" title="{escape(score.recency_reason, quote=True)}">
      <span class="metric-label">Recency (10%)</span>
      <span class="metric-val">{score.recency}/5</span>
    </div>
  </div>

  <div class="card-actions">
    <a class="action-link primary" href="{_safe_href(paper.url)}" target="_blank" rel="noopener noreferrer">Read Paper &rarr;</a>{code_link}
  </div>
</article>"""


def _render_runners_up(runners_up: list[RankedPaper], limit: int = 5) -> str:
    if not runners_up:
        return ""
    rows: list[str] = []
    for idx, entry in enumerate(runners_up[:limit], start=6):
        label, track_cls = _track_label(entry.paper.track)
        rows.append(
            f"""<tr>
  <td class="ru-rank">#{idx}</td>
  <td>
    <a href="{_safe_href(entry.paper.url)}" target="_blank" rel="noopener noreferrer">{escape(entry.paper.title)}</a>
    <div class="ru-sub">{escape(_format_authors(entry.paper.authors, max_display=3))}</div>
  </td>
  <td><span class="track-pill {track_cls}">{escape(label)}</span></td>
  <td class="ru-score">{entry.score.total_score:.1f}</td>
</tr>"""
        )
    return f"""<section class="section-box">
  <h2 class="section-heading">Runners-Up (Also on Our Radar)</h2>
  <table class="runners-table">
    <thead>
      <tr>
        <th>#</th>
        <th>Paper</th>
        <th>Track</th>
        <th>Score</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table>
</section>"""


def render_newsletter_html(issue: WeeklyIssue) -> str:
    """Render a complete, self-contained HTML newsletter for a WeeklyIssue."""
    try:
        end_d = date.fromisoformat(issue.run_date[:10])
        start_d = end_d - timedelta(days=issue.window_days)
        date_window = f"{start_d.strftime('%b %d, %Y')} &ndash; {end_d.strftime('%b %d, %Y')}"
    except ValueError:
        date_window = escape(issue.run_date)

    harness_count = sum(1 for p in issue.top_papers if p.paper.track == "harness")
    ar_count = sum(1 for p in issue.top_papers if p.paper.track == "autoregressive")

    topic_counts: Counter[str] = Counter()
    author_list: list[str] = []
    seen_authors: set[str] = set()
    for entry in issue.top_papers:
        for topic in entry.paper.topics:
            if topic.strip():
                topic_counts[topic.strip()] += 1
        for author in entry.paper.authors[:4]:
            clean = author.strip()
            if clean and clean not in seen_authors:
                seen_authors.add(clean)
                author_list.append(clean)

    top_topics_html = "".join(
        f'<span class="topic-tag">{escape(t)} ({c})</span>'
        for t, c in topic_counts.most_common(12)
    )
    authors_html = ", ".join(escape(a) for a in author_list[:20]) or "None recorded"

    cards_html = "\n".join(_render_paper_card(p) for p in issue.top_papers)
    runners_up_html = _render_runners_up(issue.runners_up)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Research Weekly &mdash; {escape(issue.run_date)}</title>
  <style>
    :root {{
      --bg: #f6f7fb;
      --surface: #ffffff;
      --text: #141824;
      --muted: #5a6375;
      --border: #e3e7f0;
      --accent: #2563eb;
      --harness-bg: #eef2ff;
      --harness-fg: #3730a3;
      --ar-bg: #ecfdf5;
      --ar-fg: #065f46;
      --highlight-bg: #f8fafc;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 32px 16px 56px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
      line-height: 1.55;
    }}
    .container {{
      max-width: 780px;
      margin: 0 auto;
    }}
    .masthead {{
      background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #1d4ed8 100%);
      color: #ffffff;
      padding: 32px 32px 28px;
      border-radius: 16px;
      margin-bottom: 24px;
    }}
    .kicker {{
      font-size: 12px;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: #93c5fd;
      font-weight: 700;
      margin-bottom: 8px;
    }}
    .masthead h1 {{
      margin: 0 0 8px;
      font-size: 28px;
      line-height: 1.2;
      letter-spacing: -0.02em;
    }}
    .masthead-sub {{
      margin: 0 0 18px;
      color: #cbd5e1;
      font-size: 15px;
    }}
    .masthead-stats {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      font-size: 13px;
    }}
    .stat-chip {{
      background: rgba(255, 255, 255, 0.12);
      border: 1px solid rgba(255, 255, 255, 0.18);
      padding: 5px 11px;
      border-radius: 999px;
      color: #f8fafc;
    }}
    .section-box {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px 24px;
      margin-bottom: 22px;
    }}
    .section-heading {{
      margin: 0 0 14px;
      font-size: 17px;
      letter-spacing: -0.01em;
      color: var(--text);
    }}
    .radar-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 18px;
    }}
    .radar-col h3 {{
      margin: 0 0 10px;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }}
    .theme-list {{
      list-style: none;
      padding: 0;
      margin: 0;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .theme-item {{
      background: var(--highlight-bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
    }}
    .theme-name {{
      font-weight: 700;
      font-size: 14px;
      margin-bottom: 3px;
    }}
    .theme-why {{
      font-size: 13px;
      color: var(--muted);
    }}
    .theme-signals {{
      font-size: 12px;
      color: #475569;
      margin-top: 4px;
    }}
    .paper-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px 24px;
      margin-bottom: 18px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .card-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
    }}
    .card-badges {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .rank-badge {{
      display: inline-block;
      background: #0f172a;
      color: #ffffff;
      font-weight: 700;
      font-size: 12px;
      padding: 3px 9px;
      border-radius: 6px;
    }}
    .track-pill {{
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      padding: 3px 10px;
      border-radius: 999px;
    }}
    .track-harness {{
      background: var(--harness-bg);
      color: var(--harness-fg);
    }}
    .track-ar {{
      background: var(--ar-bg);
      color: var(--ar-fg);
    }}
    .score-pill {{
      font-weight: 700;
      font-size: 14px;
      color: #0f172a;
      background: #f1f5f9;
      padding: 4px 10px;
      border-radius: 8px;
    }}
    .score-max {{
      font-weight: 500;
      font-size: 12px;
      color: var(--muted);
    }}
    .paper-title {{
      margin: 0 0 6px;
      font-size: 20px;
      line-height: 1.3;
    }}
    .paper-title a {{
      color: var(--text);
      text-decoration: none;
    }}
    .paper-title a:hover {{
      color: var(--accent);
      text-decoration: underline;
    }}
    .paper-meta {{
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 12px;
    }}
    .topic-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 14px;
    }}
    .topic-tag {{
      font-size: 12px;
      background: #f1f5f9;
      color: #334155;
      padding: 2px 9px;
      border-radius: 999px;
      border: 1px solid #e2e8f0;
    }}
    .why-trending {{
      background: #eff6ff;
      border-left: 3px solid var(--accent);
      padding: 10px 13px;
      border-radius: 0 8px 8px 0;
      font-size: 14px;
      margin-bottom: 12px;
    }}
    .paper-summary {{
      margin: 0 0 12px;
      font-size: 15px;
      color: #1f2937;
    }}
    .buzz-list {{
      margin: 0 0 14px;
      padding-left: 18px;
      font-size: 13px;
      color: var(--muted);
    }}
    .buzz-list li {{
      margin-bottom: 3px;
    }}
    .score-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      padding: 10px 12px;
      background: var(--highlight-bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      margin-bottom: 14px;
    }}
    .metric {{
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}
    .metric-label {{
      font-size: 11px;
      color: var(--muted);
    }}
    .metric-val {{
      font-size: 14px;
      font-weight: 700;
      color: var(--text);
    }}
    .card-actions {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }}
    .action-link {{
      display: inline-block;
      font-size: 13px;
      font-weight: 600;
      padding: 7px 13px;
      border-radius: 8px;
      text-decoration: none;
    }}
    .action-link.primary {{
      background: var(--accent);
      color: #ffffff;
    }}
    .action-link.secondary {{
      background: #f1f5f9;
      color: #0f172a;
      border: 1px solid #cbd5e1;
    }}
    .runners-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    .runners-table th, .runners-table td {{
      text-align: left;
      padding: 9px 8px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    .runners-table th {{
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .runners-table a {{
      color: var(--text);
      font-weight: 600;
      text-decoration: none;
    }}
    .runners-table a:hover {{
      color: var(--accent);
      text-decoration: underline;
    }}
    .ru-rank {{
      color: var(--muted);
      font-weight: 700;
      width: 36px;
    }}
    .ru-sub {{
      font-size: 12px;
      color: var(--muted);
      margin-top: 2px;
    }}
    .ru-score {{
      font-weight: 700;
      text-align: right;
    }}
    .snapshot-label {{
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin: 12px 0 6px;
    }}
    .snapshot-authors {{
      font-size: 13px;
      color: #334155;
      margin: 0;
    }}
    .footer {{
      text-align: center;
      font-size: 12px;
      color: var(--muted);
      margin-top: 24px;
    }}
    @media (max-width: 600px) {{
      .masthead {{ padding: 24px 20px; }}
      .paper-card, .section-box {{ padding: 18px 16px; }}
      .score-grid {{ grid-template-columns: repeat(2, 1fr); }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="masthead">
      <div class="kicker">AI Research Weekly</div>
      <h1>Top {len(issue.top_papers)} Papers: Agent Harnesses &amp; Autoregressive Models</h1>
      <p class="masthead-sub">Curated via Gemini + Google Search grounding for {date_window}</p>
      <div class="masthead-stats">
        <span class="stat-chip">Issue Date: {escape(issue.run_date)}</span>
        <span class="stat-chip">Mix: {harness_count} Harness &middot; {ar_count} Autoregressive</span>
        <span class="stat-chip">Model: {escape(issue.model)}</span>
      </div>
    </header>

    <section class="section-box">
      <h2 class="section-heading">This Week's Trend Radar</h2>
      <div class="radar-grid">
        <div class="radar-col">
          <h3>Agent Harnesses</h3>
          <ul class="theme-list">
            {_render_theme_items(issue.trend_radar.harness_themes)}
          </ul>
        </div>
        <div class="radar-col">
          <h3>Autoregressive Models</h3>
          <ul class="theme-list">
            {_render_theme_items(issue.trend_radar.autoregressive_themes)}
          </ul>
        </div>
      </div>
    </section>

    <main>
      {cards_html}
    </main>

    {runners_up_html}

    <section class="section-box">
      <h2 class="section-heading">Recorded Topics &amp; Authors Snapshot</h2>
      <div class="snapshot-label">Top Topics</div>
      <div class="topic-row">{top_topics_html}</div>
      <div class="snapshot-label">Featured Authors</div>
      <p class="snapshot-authors">{authors_html}</p>
    </section>

    <footer class="footer">
      Generated automatically by <strong>ai_research_weekly</strong> &middot;
      Ranking weights: Momentum 35% &middot; Buzz 30% &middot; Novelty 25% &middot; Recency 10%
    </footer>
  </div>
</body>
</html>
"""


def write_newsletter_html(issue: WeeklyIssue, output_dir: str | Path) -> Path:
    """Render and save the weekly HTML newsletter to `<output_dir>/<run_date>.html`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{issue.run_date}.html"
    out_path.write_text(render_newsletter_html(issue), encoding="utf-8")
    return out_path
