"""core/campaign_status.py — pure loader: manifest-first, tolerant, lock-safe."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.campaign_status import load_campaign_status, try_db_stats  # noqa: E402

MANIFEST = {
    "campaign": "news5y",
    "generated_at": "2026-07-07T00:00:00+00:00",
    "elapsed_s": 12.5,
    "chunks": {"pending": 5, "scraped": 3, "failed": 1, "skipped": 0, "total": 9},
    "articles_total": 42,
    "articles_unscored_finbert": 7,
    "date_span": ["2021-01-01", "2021-03-31"],
    "per_ticker_coverage_days": {"AAPL": 10},
    "per_outlet_articles": {"cnbc": 42},
    "exports": {"market_csv": "data\\news_campaign\\news_market_daily.csv"},
    "throttled": False,
    "last_error": None,
    "done": False,
}


def test_load_status_parses_manifest_and_runs(tmp_path):
    cdir = tmp_path / "campaign"
    cdir.mkdir()
    (cdir / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    lines = [
        json.dumps({"ts": "2026-07-06T01:00:00+00:00", "verb": "plan"}),
        "{ this line is torn garbage",
        json.dumps({"ts": "2026-07-06T02:00:00+00:00", "verb": "run"}),
    ]
    (cdir / "runs.jsonl").write_text("\n".join(lines), encoding="utf-8")

    edir = tmp_path / "exports"
    edir.mkdir()
    (edir / "coverage.json").write_text("{}", encoding="utf-8")

    status = load_campaign_status(cdir, edir)
    assert status["manifest"]["articles_total"] == 42
    # newest first, malformed line skipped
    assert [r["verb"] for r in status["runs"]] == ["run", "plan"]
    assert "coverage.json" in status["export_files"]


def test_missing_dir_degrades_to_empty(tmp_path):
    status = load_campaign_status(tmp_path / "nope", tmp_path / "nope2")
    assert status["manifest"] is None
    assert status["runs"] == []
    assert status["export_files"] == {}


def test_corrupt_manifest_is_none(tmp_path):
    cdir = tmp_path / "c"
    cdir.mkdir()
    (cdir / "manifest.json").write_text("not json", encoding="utf-8")
    assert load_campaign_status(cdir, tmp_path)["manifest"] is None


def test_try_db_stats_missing_db_is_none(tmp_path):
    assert try_db_stats(tmp_path / "absent.duckdb") is None


def test_try_db_stats_reads_real_store(tmp_path):
    import duckdb

    db = tmp_path / "articles.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE articles (article_id TEXT, date DATE, tone_finbert DOUBLE)")
    con.execute("CREATE TABLE chunks (chunk_id TEXT, status TEXT)")
    con.execute("INSERT INTO articles VALUES ('a', DATE '2021-01-05', NULL), "
                "('b', DATE '2021-02-01', 0.5)")
    con.execute("INSERT INTO chunks VALUES ('c1', 'scraped'), ('c2', 'pending')")
    con.close()

    stats = try_db_stats(db)
    assert stats["articles"] == 2
    assert stats["unscored_finbert"] == 1
    assert stats["chunks"] == {"scraped": 1, "pending": 1}
    assert stats["date_min"] == "2021-01-05"
