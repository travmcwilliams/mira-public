"""mira news acquisition — reconstruct a historical daily news-sentiment series.

Mira's generic discover/scrape layer is HTML-table-locked and cannot originate a
dated news series (see ``core/feature_adapters.py`` + the CLAUDE.md honest-findings
note). This package fills that gap the only way live scraping can reach the past:
by scraping the **Internet Archive Wayback Machine**, which captured news outlets'
RSS feeds in real time years ago.

Pipeline (a from-scratch replica of what GDELT does, but self-hosted):

    CDX Server API   -> enumerate every archived daily snapshot of a feed in a window
    snapshot raw-fetch (the ``id_`` trick) -> the original feed XML, no Wayback wrapper
    RSS/Atom parse   -> [published_date, headline, link, outlet]  (deduped across snaps)
    tone             -> finance lexicon (zero-dep) or FinBERT (opt-in)
    (entities)       -> headline -> ticker via a company-name map
    aggregate        -> canonical [date, news_tone, confidence, n_articles, news_volume]

Everything is cached to disk, so a backfill is reproducible and re-runs are free,
and each headline is dated by its own ``pubDate`` (point-in-time honest).

Public API:
    from news.backfill import build_series, main   # orchestrator + CLI
    from news.wayback import cdx_snapshots, fetch_snapshot_raw
    from news.tone import LexiconToneScorer, make_tone_scorer
"""

from __future__ import annotations

__all__ = [
    "OUTLETS",
    "build_series",
    "cdx_snapshots",
    "fetch_snapshot_raw",
]

# Wayback-verified financial RSS feeds. Density varies hard by outlet/year
# (measured via CDX, 2021-2026): CNBC is dense in 2021, NYT Business carries
# 2022-2025. Stitch a basket to cover the full window; add more as you probe them.
OUTLETS: dict[str, str] = {
    # dense, all-year (CDX-verified 2021-2026) — the core basket
    "cnbc": "www.cnbc.com/id/100003114/device/rss/rss.html",
    "cnbc_markets": "www.cnbc.com/id/20910258/device/rss/rss.html",
    "cnbc_investing": "www.cnbc.com/id/15839069/device/rss/rss.html",
    "nyt_business": "rss.nytimes.com/services/xml/rss/nyt/Business.xml",
    "nyt_economy": "rss.nytimes.com/services/xml/rss/nyt/Economy.xml",
    "nyt_dealbook": "rss.nytimes.com/services/xml/rss/nyt/DealBook.xml",  # M&A/earnings = ticker-rich
    "nyt_technology": "rss.nytimes.com/services/xml/rss/nyt/Technology.xml",
    # thinner / regional — kept as optional add-ons
    "cnbc_finance": "www.cnbc.com/id/10000664/device/rss/rss.html",
    "yahoo_finance": "finance.yahoo.com/news/rssindex",
    "seekingalpha": "seekingalpha.com/market_currents.xml",
    "marketwatch": "feeds.marketwatch.com/marketwatch/topstories/",
}

# A convenient handle for the CDX-verified dense set used by the per-ticker study.
WIDE_BASKET = ("cnbc", "cnbc_markets", "cnbc_investing",
               "nyt_business", "nyt_economy", "nyt_dealbook", "nyt_technology")
