"""Offline tests for the Wayback news scraper — no network.

Feeds are injected as fixture bytes; the Wayback client is monkeypatched so the
CDX/snapshot layer is exercised purely from the on-disk cache.
"""

from __future__ import annotations

import sys
from pathlib import Path

# acquire/ is a sys.path root (mira convention), so `news` imports as top-level.
_ACQUIRE = Path(__file__).resolve().parents[1] / "acquire"
if str(_ACQUIRE) not in sys.path:
    sys.path.insert(0, str(_ACQUIRE))

from news import backfill  # noqa: E402
from news.entities import TickerMatcher  # noqa: E402
from news.parse import parse_feed  # noqa: E402
from news.tone import FinbertToneScorer, LexiconToneScorer, make_tone_scorer  # noqa: E402
from news.wayback import Snapshot  # noqa: E402

RSS_FIXTURE = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <title>Test Biz</title>
  <item>
    <title>Apple shares surge on record profit and strong growth</title>
    <link>http://example.com/a</link>
    <pubDate>Tue, 15 Jun 2021 13:04:00 GMT</pubDate>
  </item>
  <item>
    <title>Boeing plunges as losses mount and lawsuit fears grow</title>
    <link>http://example.com/b</link>
    <pubDate>Wed, 16 Jun 2021 09:00:00 GMT</pubDate>
  </item>
</channel></rss>"""

ATOM_FIXTURE = b"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Microsoft beats estimates; cloud momentum accelerates</title>
    <link rel="alternate" href="http://example.com/c"/>
    <published>2021-06-15T08:00:00Z</published>
  </entry>
</feed>"""


# --- parse ------------------------------------------------------------------

def test_parse_rss_dates_and_titles():
    heads = parse_feed(RSS_FIXTURE, "test")
    assert len(heads) == 2
    assert heads[0].date == "2021-06-15"
    assert "Apple" in heads[0].title
    assert heads[0].link == "http://example.com/a"


def test_parse_atom():
    heads = parse_feed(ATOM_FIXTURE, "test")
    assert len(heads) == 1
    assert heads[0].date == "2021-06-15"
    assert heads[0].link == "http://example.com/c"


def test_parse_garbage_returns_empty():
    assert parse_feed(b"not xml at all", "x") == []


# --- tone -------------------------------------------------------------------

def test_lexicon_tone_polarity():
    s = LexiconToneScorer()
    pos, cpos = s.score("record profit and strong growth, shares surge")
    neg, cneg = s.score("losses mount, plunge, bankruptcy fears")
    assert pos > 0 and neg < 0
    assert 0 < cpos <= 1 and 0 < cneg <= 1


def test_lexicon_negation_flips():
    s = LexiconToneScorer()
    plain, _ = s.score("growth")
    flipped, _ = s.score("no growth")
    assert plain > 0 >= flipped


def test_neutral_text_zero():
    tone, conf = LexiconToneScorer().score("the company held a meeting today")
    assert tone == 0.0 and conf == 0.0


def test_finbert_scorer_returns_bounded_output():
    # Contract holds whether or not transformers is installed; must never raise.
    sc = make_tone_scorer("finbert")
    tone, conf = sc.score("Apple profit surges")
    assert isinstance(tone, float) and tone in (-1.0, 0.0, 1.0)
    assert 0.0 <= conf <= 1.0


def test_finbert_scorer_degrades_when_adapter_missing():
    # Simulate transformers-absent by forcing the adapter to None -> (0.0, 0.0), no raise.
    sc = FinbertToneScorer()
    sc._adapter = None
    tone, conf = sc.score("Apple profit surges")
    assert tone == 0.0 and conf == 0.0


# --- entities ---------------------------------------------------------------

def test_ticker_match_word_boundary():
    m = TickerMatcher()
    assert m.match("Apple unveils new chip") == {"AAPL"}
    assert m.match("apple pie recipe") == {"AAPL"}  # 'apple' alias is intentional
    assert "AAPL" not in m.match("pineapple harvest")  # boundary guard


def test_ticker_match_multi():
    got = TickerMatcher().match("Microsoft and Nvidia rally; Tesla slips")
    assert got == {"MSFT", "NVDA", "TSLA"}


# --- orchestration (network monkeypatched) ----------------------------------

class _FakeWB:
    """Stand-in for Wayback: returns two snapshots, both yielding the RSS fixture."""
    def __init__(self, *a, **k):
        pass

    def cdx_snapshots(self, url, start, end, **kw):
        return [
            Snapshot("20210615120000", url, "200", "application/xml"),
            Snapshot("20210616120000", url, "200", "application/xml"),  # overlap -> dedup
        ]

    def fetch_snapshot_raw(self, snap):
        return RSS_FIXTURE


def test_build_series_dedups_and_aggregates(monkeypatch, tmp_path):
    monkeypatch.setattr(backfill, "Wayback", _FakeWB)
    market, per_ticker, stats = backfill.build_series(
        ["test_outlet"], "2021-06-01", "2021-07-01",
        cache_dir=tmp_path, per_ticker=True, progress=False)

    # 2 snapshots x 2 headlines = 4 raw, deduped to 2 unique
    assert stats.headlines_raw == 4
    assert stats.headlines_unique == 2
    # aggregated to 2 distinct dates
    assert set(market["date"]) == {"2021-06-15", "2021-06-16"}
    # canonical columns present
    for col in ("date", "news_tone", "confidence", "n_articles", "news_volume"):
        assert col in market.columns
    # Apple headline is positive, Boeing headline negative
    apple_day = market[market["date"] == "2021-06-15"].iloc[0]
    boeing_day = market[market["date"] == "2021-06-16"].iloc[0]
    assert apple_day["news_tone"] > 0
    assert boeing_day["news_tone"] < 0
    # per-ticker exploded AAPL + BA
    assert per_ticker is not None
    assert set(per_ticker["ticker"]) >= {"AAPL", "BA"}


def test_build_series_empty_window(monkeypatch, tmp_path):
    monkeypatch.setattr(backfill, "Wayback", _FakeWB)
    market, per_ticker, stats = backfill.build_series(
        ["test_outlet"], "2019-01-01", "2019-02-01",  # fixture dates fall outside
        cache_dir=tmp_path, progress=False)
    assert market.empty
    assert stats.dated_in_window == 0
