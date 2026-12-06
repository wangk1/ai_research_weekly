# AI Research Weekly

Minimal Python agent powered by the **Gemini Interactions API** (`google-genai`) and **Google Search grounding** that discovers recent AI research across **Agent Harnesses** and **Autoregressive Models**, ranks them by weekly trendiness, records authors and topics, and generates a self-contained Top-5 **HTML newsletter**.

## How It Works

1. **Weekly Trend Radar** (`gemini_agent.py`): Searches the past 7 days of Hugging Face Daily Papers, arXiv, Hacker News, Reddit, GitHub, and lab blogs to surface the hottest sub-themes in **Agent Harnesses** and **Autoregressive Models**.
2. **Paper Discovery** (`gemini_agent.py`): Runs Google Search–grounded discovery per track, extracting verifiable URLs, authors, affiliations, topics, publication dates, summaries, and community buzz signals.
3. **Trendiness Ranking — Option A** (`gemini_agent.py` + `ranker.py`):
   - Sends the deduplicated candidate pool + Weekly Trend Radar to Gemini in a single batch call for calibrated 1–5 rubric scoring on **Momentum (35%)**, **Web/Community Buzz (30%)**, and **Novelty & Practicality (25%)**.
   - Computes **Recency (10%)** and the weighted `0–100` score deterministically in Python.
   - Enforces a balanced Top-5 mix (at least **2 Agent Harness** + **2 Autoregressive** + **1 highest remaining**) and an anti-redundancy cap (max 2 per narrow sub-topic or lab), while excluding papers already featured in prior weeks.
4. **HTML Newsletter Generation** (`newsletter.py`): Writes a responsive, self-contained newsletter to `newsletters/YYYY-MM-DD.html` with the Top 5 papers, score breakdowns, trend radar, runners-up, and author/topic snapshot.
5. **Author & Topic Recording** (`storage.py`): Saves all scored papers (winners and runners-up), weekly run logs, and aggregated `authors_index` and `topics_index` to `data/papers.json`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export GEMINI_API_KEY="your-gemini-api-key"
```

## Usage

```bash
# Run with defaults (7-day window, Top 5, gemini-4-hydrogen)
python run_weekly.py

# Customize model, lookback window, or output paths
python run_weekly.py --days 7 --model gemini-4-argon --output-dir newsletters --data-path data/papers.json
```

Outputs:
- `newsletters/YYYY-MM-DD.html` — self-contained weekly Top-5 HTML newsletter
- `data/papers.json` — full paper history, score breakdowns, `authors_index`, and `topics_index`

## Tests

```bash
pytest
```
