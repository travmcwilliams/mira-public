"""Offline tests for the long-run news campaign — no network.

Same conventions as test_news_wayback.py: the Wayback client is monkeypatched
with a fake serving fixture bytes, so plan/scrape/score/export/manifest are
exercised end-to-end against a tmp DuckDB with zero archive.org traffic.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import requests

# acquire/ is a sys.path root (mira convention), so `news` imports as top-level.
_ACQUIRE = Path(__file__).resolve().parents[1] / "acquire"
if str(_ACQUIRE) not in sys.path:
    sys.path.insert(0, str(_ACQUIRE))

from news import campaign, store  # noqa: E402
from news.wayback import Snapshot  # noqa: E402

RSS_JUNE = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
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

# Same Apple headline, republished with a LATER pubDate — dedup must keep June 15.
RSS_JULY = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>Apple shares surge on record profit and strong growth</title>
    <link>http://example.com/a2</link>
    <pubDate>Thu, 01 Jul 2021 10:00:00 GMT</pubDate>
  </item>
</channel></rss>"""


class _FakeWB:
    """Serves one snapshot per CDX month; June yields RSS_JUNE, July RSS_JULY."""

    def __init__(self, *a, **k):
        pass

    def cdx_snapshots(self, url, start, end, **kw):
        ts = start.replace("-", "") + "120000"
        return [Snapshot(ts, url, "200", "application/xml")]

    def fetch_snapshot_raw(self, snap):
        return RSS_JULY if snap.timestamp.startswith("202107") else RSS_JUNE


class _FakeFinbert:
    def __init__(self, *a, **k):
        pass

    batch_available = True

    def score_batch(self, texts, batch_size=64):
        return [(0.5, 0.9)] * len(texts)


@pytest.fixture
def cfg(tmp_path):
    data = {
        "version": 1,
        "campaign": "test",
        "window": {"start": "2021-06-01", "end": "2021-07-31"},
        "outlets": {
            "test_outlet": {"feeds": ["example.com/feed.xml"], "mode": "wayback",
                            "priority": 1, "active_range": [None, None]},
            "late_outlet": {"feeds": ["example.com/late.xml"], "mode": "wayback",
                            "priority": 2, "active_range": ["2021-07-01", None]},
        },
    }
    p = tmp_path / "outlets.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


@pytest.fixture
def con():
    c = store.open_db(":memory:")
    yield c
    c.close()


# --- outlets registry ---------------------------------------------------------

def test_load_outlets_rejects_ungoverned_live_mode(tmp_path):
    """Live mode is no longer refused outright — it is refused without a policy block.

    Superseded the old blanket rejection (owner decision 2026-07-23): live collection is
    permitted, but only through the OMLi governed fetch path, which is what the `policy`
    block declares. An outlet that names no policy still cannot be fetched live.
    See tests/test_news_live_mode.py for the governed path itself.
    """
    p = tmp_path / "outlets.json"
    p.write_text(json.dumps({"outlets": {"x": {"feeds": ["a.com/rss"],
                                               "mode": "live"}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="policy"):
        campaign.load_outlets(p)


def test_select_outlets_core_vs_all(cfg):
    c = campaign.load_outlets(cfg)
    assert set(campaign.select_outlets(c, "core")) == {"test_outlet"}
    assert set(campaign.select_outlets(c, "all")) == {"test_outlet", "late_outlet"}
    with pytest.raises(ValueError, match="unknown outlet"):
        campaign.select_outlets(c, "nope")


# --- plan -----------------------------------------------------------------------

def test_plan_idempotent_and_active_range_clips(cfg, con):
    c = campaign.load_outlets(cfg)
    # test_outlet: 2021-06 + 2021-07; late_outlet clipped to 2021-07 only.
    assert campaign.plan_chunks(c, con, selector="all") == 3
    assert campaign.plan_chunks(c, con, selector="all") == 0  # idempotent
    months = {ch["chunk_id"] for ch in store.pending_chunks(con)}
    assert months == {"test_outlet|2021-06", "test_outlet|2021-07",
                      "late_outlet|2021-07"}


# --- scrape + dedup -------------------------------------------------------------

def _scrape_all(cfg_path, con, monkeypatch, **kw):
    monkeypatch.setattr(campaign, "Wayback", _FakeWB)
    c = campaign.load_outlets(cfg_path)
    campaign.plan_chunks(c, con, selector="core")
    return campaign.run_scrape(con, c, time_budget_s=60, progress=False, **kw)


def test_scrape_dedups_and_keeps_earliest(cfg, con, monkeypatch):
    stats = _scrape_all(cfg, con, monkeypatch)
    assert stats["chunks_done"] == 2 and stats["chunks_failed"] == 0
    # July re-publishes the Apple headline; the June 15 instance must win.
    rows = con.execute(
        "SELECT title, date FROM articles ORDER BY date").fetchall()
    assert len(rows) == 2
    apple = con.execute(
        "SELECT date FROM articles WHERE title LIKE 'Apple%'").fetchone()
    assert str(apple[0]) == "2021-06-15"
    assert store.chunk_counts(con)["scraped"] == 2
    # lexicon tone stamped inline; tickers matched
    tone, tickers = con.execute(
        "SELECT tone_lexicon, tickers FROM articles WHERE title LIKE 'Apple%'"
    ).fetchone()
    assert tone > 0 and json.loads(tickers) == ["AAPL"]


def test_scrape_resume_after_max_chunks(cfg, con, monkeypatch):
    stats = _scrape_all(cfg, con, monkeypatch, max_chunks=1)
    assert stats["chunks_done"] == 1
    assert store.chunk_counts(con)["pending"] == 1
    c = campaign.load_outlets(cfg)
    stats2 = campaign.run_scrape(con, c, time_budget_s=60, progress=False)
    assert stats2["chunks_done"] == 1
    assert store.chunk_counts(con)["pending"] == 0
    assert con.execute("SELECT count(*) FROM articles").fetchone()[0] == 2  # no dupes


def test_scrape_midchunk_crash_leaves_chunk_pending(cfg, con, monkeypatch):
    monkeypatch.setattr(campaign, "Wayback", _FakeWB)
    c = campaign.load_outlets(cfg)
    campaign.plan_chunks(c, con, selector="core")
    chunk = store.pending_chunks(con)[0]
    real_mark = store.mark_chunk

    def boom(*a, **k):
        raise RuntimeError("kill mid-transaction")

    monkeypatch.setattr(store, "mark_chunk", boom)
    with pytest.raises(RuntimeError):
        campaign.scrape_chunk(chunk, c["outlets"][chunk["outlet"]], _FakeWB(),
                              campaign.TickerMatcher(),
                              campaign.LexiconToneScorer(), con)
    monkeypatch.setattr(store, "mark_chunk", real_mark)
    # transaction rolled back: no articles, chunk still pending
    assert con.execute("SELECT count(*) FROM articles").fetchone()[0] == 0
    assert {ch["chunk_id"] for ch in store.pending_chunks(con)} >= {chunk["chunk_id"]}
    # re-run completes it without duplicates
    campaign.run_scrape(con, c, time_budget_s=60, progress=False)
    assert store.chunk_counts(con)["pending"] == 0
    assert con.execute("SELECT count(*) FROM articles").fetchone()[0] == 2


def test_scrape_outlets_filter_restricts_run_not_plan(cfg, con, monkeypatch):
    monkeypatch.setattr(campaign, "Wayback", _FakeWB)
    c = campaign.load_outlets(cfg)
    campaign.plan_chunks(c, con, selector="all")  # 3 chunks across 2 outlets
    stats = campaign.run_scrape(con, c, time_budget_s=60, progress=False,
                                outlets_filter="late_outlet")
    assert stats["chunks_done"] == 1
    counts = store.chunk_counts(con)
    assert counts["scraped"] == 1 and counts["pending"] == 2  # plan untouched
    done = con.execute(
        "SELECT outlet FROM chunks WHERE status='scraped'").fetchall()
    assert done == [("late_outlet",)]


def test_scrape_circuit_breaker_marks_throttled(cfg, con, monkeypatch):
    class _DownWB(_FakeWB):
        def cdx_snapshots(self, url, start, end, **kw):
            raise requests.ConnectionError("archive.org refusing")

    monkeypatch.setattr(campaign, "Wayback", _DownWB)
    c = campaign.load_outlets(cfg)
    campaign.plan_chunks(c, con, selector="all")  # 3 chunks > streak limit
    stats = campaign.run_scrape(con, c, time_budget_s=60, progress=False)
    assert stats["throttled"] is True
    assert stats["chunks_failed"] == campaign.FAILURE_STREAK_LIMIT
    assert stats["last_error"]


# --- score ----------------------------------------------------------------------

def test_score_stage_fills_only_null_and_is_idempotent(cfg, con, monkeypatch):
    _scrape_all(cfg, con, monkeypatch)
    monkeypatch.setattr(campaign, "FinbertToneScorer", _FakeFinbert)
    stats = campaign.run_score(con, time_budget_s=60, progress=False)
    assert stats["scored"] == 2 and stats["remaining"] == 0
    model = con.execute("SELECT DISTINCT tone_model FROM articles").fetchall()
    assert model == [(campaign.FINBERT_MODEL_TAG,)]
    # second run is a no-op
    stats2 = campaign.run_score(con, time_budget_s=60, progress=False)
    assert stats2["scored"] == 0


def test_score_unavailable_never_stamps_zeros(cfg, con, monkeypatch):
    _scrape_all(cfg, con, monkeypatch)

    class _NoFinbert(_FakeFinbert):
        batch_available = False

    monkeypatch.setattr(campaign, "FinbertToneScorer", _NoFinbert)
    stats = campaign.run_score(con, time_budget_s=60, progress=False)
    assert stats["scored"] == 0
    assert stats["remaining"] == 2       # rows stay unscored, not zeroed
    assert "unavailable" in stats["last_error"]


# --- export ---------------------------------------------------------------------

def test_export_writes_atomic_canonical_csvs(cfg, con, monkeypatch, tmp_path):
    _scrape_all(cfg, con, monkeypatch)
    out = tmp_path / "exports"
    paths = campaign.run_export(con, out_dir=out, tone_policy="lexicon")
    market = (out / "news_market_daily.csv").read_text(encoding="utf-8")
    assert market.splitlines()[0] == "date,news_tone,confidence,n_articles,news_volume"
    per_ticker = (out / "news_by_ticker_daily.csv").read_text(encoding="utf-8")
    assert per_ticker.splitlines()[0] == \
        "date,ticker,news_tone,confidence,n_articles,news_volume"
    assert "AAPL" in per_ticker and "BA" in per_ticker
    coverage = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
    assert coverage["articles_total"] == 2
    assert coverage["per_ticker_coverage_days"]["AAPL"] == 1
    assert not [p for p in out.iterdir() if ".tmp." in p.name]  # no residue
    assert set(paths) == {"market_csv", "per_ticker_csv", "coverage_json"}


def test_export_finbert_strict_drops_unscored(cfg, con, monkeypatch, tmp_path):
    _scrape_all(cfg, con, monkeypatch)
    out = tmp_path / "exports"
    campaign.run_export(con, out_dir=out, tone_policy="finbert-strict")
    market = (out / "news_market_daily.csv").read_text(encoding="utf-8")
    assert len(market.splitlines()) == 1  # header only: nothing FinBERT-scored yet


def test_atomic_write_failure_preserves_prior_file(tmp_path, monkeypatch):
    target = tmp_path / "series.csv"
    store.atomic_write(target, "good,data\n")

    def boom(src, dst):
        raise OSError("disk pulled")

    monkeypatch.setattr(store.os, "replace", boom)
    with pytest.raises(OSError):
        store.atomic_write(target, "half,written\n")
    monkeypatch.undo()
    assert target.read_text(encoding="utf-8") == "good,data\n"
    assert not [p for p in tmp_path.iterdir() if ".tmp." in p.name]


# --- manifest -------------------------------------------------------------------

def test_manifest_done_only_when_fully_complete(cfg, con, monkeypatch, tmp_path):
    _scrape_all(cfg, con, monkeypatch)
    monkeypatch.setattr(campaign, "FinbertToneScorer", _FakeFinbert)
    cdir = tmp_path / "campaign"

    # scraped but unscored + no exports -> not done
    p = campaign.write_manifest(con, campaign_dir=cdir)
    m = json.loads(p.read_text(encoding="utf-8"))
    for key in ("campaign", "chunks", "articles_total", "articles_unscored_finbert",
                "date_span", "per_ticker_coverage_days", "per_outlet_articles",
                "exports", "throttled", "last_error", "done"):
        assert key in m
    assert m["done"] is False and m["chunks"]["pending"] == 0

    campaign.run_score(con, time_budget_s=60, progress=False)
    exports = campaign.run_export(con, out_dir=tmp_path / "exports")
    m2 = json.loads(campaign.write_manifest(
        con, campaign_dir=cdir, exports=exports).read_text(encoding="utf-8"))
    assert m2["done"] is True
    assert m2["articles_unscored_finbert"] == 0


# --- CLI ------------------------------------------------------------------------

def test_cli_run_zero_budget_still_writes_manifest(cfg, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(campaign, "Wayback", _FakeWB)
    monkeypatch.setattr(campaign, "FinbertToneScorer", _FakeFinbert)
    db = tmp_path / "campaign.duckdb"
    rc = campaign.main([
        "run", "--db", str(db), "--outlets-config", str(cfg),
        "--campaign-dir", str(tmp_path / "campaign"),
        "--out-dir", str(tmp_path / "exports"),
        "--time-budget-s", "0",
    ])
    assert rc == 0
    out_lines = capsys.readouterr().out.strip().splitlines()
    manifest_path = Path(out_lines[-1])  # readback contract: last line = manifest
    assert manifest_path.exists()
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    # zero budget: planned but nothing scraped; export still wrote (empty) CSVs
    assert m["chunks"]["total"] == 2 and m["chunks"]["pending"] == 2
    assert Path(m["exports"]["market_csv"]).exists()


def test_cli_full_run_then_status_json(cfg, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(campaign, "Wayback", _FakeWB)
    monkeypatch.setattr(campaign, "FinbertToneScorer", _FakeFinbert)
    db = tmp_path / "campaign.duckdb"
    common = ["--db", str(db), "--outlets-config", str(cfg),
              "--campaign-dir", str(tmp_path / "campaign")]
    rc = campaign.main(["run", *common,
                        "--out-dir", str(tmp_path / "exports"),
                        "--time-budget-s", "300"])
    assert rc == 0
    capsys.readouterr()
    rc = campaign.main(["status", *common, "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    m = json.loads(out[:out.rindex("}") + 1])
    assert m["chunks"]["pending"] == 0
    assert m["articles_unscored_finbert"] == 0
    # runs.jsonl got one line per invocation
    lines = (tmp_path / "campaign" / "runs.jsonl").read_text(
        encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


# --- retag ------------------------------------------------------------------


def test_retag_applies_new_map_across_store(cfg, con, monkeypatch, tmp_path):
    """A bigger ticker map re-tags EXISTING articles without re-scraping —
    same philosophy as the score stage: upgrade the interpretation, keep the
    scrape. Second pass with the same map must be a no-op (idempotent)."""
    monkeypatch.setattr(campaign, "Wayback", _FakeWB)
    c = campaign.load_outlets(cfg)
    campaign.plan_chunks(c, con, selector="core")
    campaign.run_scrape(con, c, time_budget_s=60, progress=False)

    before = dict(con.execute("SELECT title, tickers FROM articles").fetchall())
    assert any("AAPL" in (t or "") for t in before.values())  # curated default hit

    m = tmp_path / "map.csv"
    m.write_text("ticker,name\nAPL2,Apple\nBOE2,Boeing\n", encoding="utf-8")
    stats = campaign.run_retag(con, ticker_map=str(m), progress=False)
    assert stats["examined"] == len(before) and stats["changed"] > 0

    after = dict(con.execute("SELECT title, tickers FROM articles").fetchall())
    joined = " ".join(v or "" for v in after.values())
    assert "APL2" in joined and "BOE2" in joined and "AAPL" not in joined

    again = campaign.run_retag(con, ticker_map=str(m), progress=False)
    assert again["changed"] == 0


def test_resolve_ticker_map_explicit_wins():
    assert campaign._resolve_ticker_map("x.csv") == "x.csv"
