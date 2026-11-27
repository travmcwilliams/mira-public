"""Durable article-level store for the long-run news campaign — dedicated DuckDB.

Two tables in ``var/news_campaign/news_articles.duckdb`` (NOT the demo
``acquire/db/app.duckdb`` — that stays untouched):

  * ``articles`` — one row per unique headline, keyed by
    ``sha1("<outlet>|<norm_title>")`` (the same dedup key the backfill uses).
    Re-runs upsert idempotently, keeping the EARLIEST ``published_utc`` (a
    headline's true publish). Lexicon tone is stamped at scrape time (free);
    FinBERT tone stays NULL until the separate ``score`` stage fills it — so a
    better model later means a re-score, never a re-scrape.
  * ``chunks`` — the campaign checkpoint: one row per (outlet x month) unit of
    scrape work. One transaction wraps a chunk's article upserts + its status
    flip, so a kill mid-chunk leaves it ``pending`` and the next invocation
    redoes it cheaply from the Wayback disk cache.

Also home to ``atomic_write`` — every exported CSV/JSON goes through
write-temp-then-``os.replace`` so consumers (downstream tools) never read a
half-written file.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import duckdb

DEFAULT_DB = "var/news_campaign/news_articles.duckdb"

_DDL = """
CREATE TABLE IF NOT EXISTS articles (
    article_id        TEXT PRIMARY KEY,
    outlet            TEXT NOT NULL,
    feed_url          TEXT,
    published_utc     TIMESTAMP,
    date              DATE,
    title             TEXT NOT NULL,
    link              TEXT,
    first_snapshot_ts TEXT,
    tickers           TEXT,
    tone_lexicon      DOUBLE,
    conf_lexicon      DOUBLE,
    tone_finbert      DOUBLE,
    conf_finbert      DOUBLE,
    tone_model        TEXT,
    scraped_at        TIMESTAMP DEFAULT current_timestamp,
    chunk_id          TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id          TEXT PRIMARY KEY,
    outlet            TEXT NOT NULL,
    month             TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'pending',
    snapshots_seen    INTEGER DEFAULT 0,
    snapshots_parsed  INTEGER DEFAULT 0,
    articles_new      INTEGER DEFAULT 0,
    started_at        TIMESTAMP,
    finished_at       TIMESTAMP,
    error             TEXT
);
"""

CHUNK_STATUSES = ("pending", "scraped", "failed", "skipped")


def open_db(db_path: str | Path = DEFAULT_DB) -> duckdb.DuckDBPyConnection:
    """Open (creating parents + schema if needed) the campaign DuckDB."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(_DDL)
    return con


def article_id(outlet: str, norm_title: str) -> str:
    """Dedup key — same shape as the backfill's ``<outlet>|<norm_title>`` key."""
    return hashlib.sha1(f"{outlet}|{norm_title}".encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# articles
# --------------------------------------------------------------------------- #

_UPSERT = """
INSERT INTO articles (article_id, outlet, feed_url, published_utc, date, title,
                      link, first_snapshot_ts, tickers, tone_lexicon,
                      conf_lexicon, chunk_id)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (article_id) DO UPDATE SET
    published_utc     = excluded.published_utc,
    date              = excluded.date,
    first_snapshot_ts = excluded.first_snapshot_ts,
    link              = excluded.link
WHERE excluded.published_utc IS NOT NULL
  AND (articles.published_utc IS NULL
       OR excluded.published_utc < articles.published_utc)
"""


def upsert_articles(con: duckdb.DuckDBPyConnection,
                    rows: Iterable[Mapping[str, Any]]) -> int:
    """Idempotent upsert; keeps the earliest ``published_utc`` per article.

    FinBERT columns are never touched here, so a re-scrape cannot clobber an
    already-scored article. Returns the number of genuinely NEW articles.
    """
    rows = list(rows)
    if not rows:
        return 0
    before = con.execute("SELECT count(*) FROM articles").fetchone()[0]
    params = [
        (r["article_id"], r["outlet"], r.get("feed_url"), r.get("published_utc"),
         r.get("date"), r["title"], r.get("link"), r.get("first_snapshot_ts"),
         r.get("tickers"), r.get("tone_lexicon"), r.get("conf_lexicon"),
         r.get("chunk_id"))
        for r in rows
    ]
    con.executemany(_UPSERT, params)
    after = con.execute("SELECT count(*) FROM articles").fetchone()[0]
    return int(after - before)


def unscored_count(con: duckdb.DuckDBPyConnection) -> int:
    return int(con.execute(
        "SELECT count(*) FROM articles WHERE tone_finbert IS NULL").fetchone()[0])


def fetch_unscored(con: duckdb.DuckDBPyConnection,
                   limit: int) -> list[tuple[str, str]]:
    """(article_id, title) batch of articles awaiting FinBERT scoring."""
    return con.execute(
        "SELECT article_id, title FROM articles WHERE tone_finbert IS NULL "
        "ORDER BY date, article_id LIMIT ?", [limit]).fetchall()


def apply_finbert_scores(con: duckdb.DuckDBPyConnection,
                         scored: Iterable[tuple[str, float, float, str]]) -> int:
    """Apply ``(article_id, tone, confidence, model_tag)`` score rows."""
    scored = list(scored)
    if not scored:
        return 0
    con.executemany(
        "UPDATE articles SET tone_finbert = ?, conf_finbert = ?, tone_model = ? "
        "WHERE article_id = ?",
        [(tone, conf, model, aid) for aid, tone, conf, model in scored])
    return len(scored)


def fetch_for_retag(con: duckdb.DuckDBPyConnection, offset: int,
                    limit: int) -> list[tuple[str, str, str | None]]:
    """(article_id, title, tickers) page in stable order — for re-tagging."""
    return con.execute(
        "SELECT article_id, title, tickers FROM articles "
        "ORDER BY article_id LIMIT ? OFFSET ?", [limit, offset]).fetchall()


def apply_tickers(con: duckdb.DuckDBPyConnection,
                  rows: Iterable[tuple[str, str]]) -> int:
    """Apply ``(article_id, tickers_json)`` re-tag rows."""
    rows = list(rows)
    if not rows:
        return 0
    con.executemany(
        "UPDATE articles SET tickers = ? WHERE article_id = ?",
        [(tickers, aid) for aid, tickers in rows])
    return len(rows)


# --------------------------------------------------------------------------- #
# chunks (the campaign checkpoint)
# --------------------------------------------------------------------------- #

def seed_chunks(con: duckdb.DuckDBPyConnection,
                pairs: Iterable[tuple[str, str]]) -> int:
    """Insert (outlet, month) work units that aren't already planned. Idempotent."""
    pairs = list(pairs)
    if not pairs:
        return 0
    before = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    con.executemany(
        "INSERT INTO chunks (chunk_id, outlet, month) VALUES (?, ?, ?) "
        "ON CONFLICT (chunk_id) DO NOTHING",
        [(f"{outlet}|{month}", outlet, month) for outlet, month in pairs])
    after = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return int(after - before)


def pending_chunks(con: duckdb.DuckDBPyConnection,
                   *, include_failed: bool = False) -> list[dict[str, str]]:
    """Chunks still owed work, oldest month first (stable, resumable order)."""
    statuses = ("pending", "failed") if include_failed else ("pending",)
    rows = con.execute(
        f"SELECT chunk_id, outlet, month FROM chunks "
        f"WHERE status IN ({','.join('?' * len(statuses))}) "
        f"ORDER BY month, outlet", list(statuses)).fetchall()
    return [{"chunk_id": c, "outlet": o, "month": m} for c, o, m in rows]


def mark_chunk(con: duckdb.DuckDBPyConnection, chunk_id: str, status: str, *,
               snapshots_seen: int = 0, snapshots_parsed: int = 0,
               articles_new: int = 0, error: str | None = None) -> None:
    if status not in CHUNK_STATUSES:
        raise ValueError(f"unknown chunk status {status!r}")
    con.execute(
        "UPDATE chunks SET status = ?, snapshots_seen = ?, snapshots_parsed = ?, "
        "articles_new = ?, error = ?, finished_at = current_timestamp "
        "WHERE chunk_id = ?",
        [status, snapshots_seen, snapshots_parsed, articles_new, error, chunk_id])


def chunk_counts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    counts = {s: 0 for s in CHUNK_STATUSES}
    for status, n in con.execute(
            "SELECT status, count(*) FROM chunks GROUP BY status").fetchall():
        counts[str(status)] = int(n)
    counts["total"] = sum(counts[s] for s in CHUNK_STATUSES)
    return counts


# --------------------------------------------------------------------------- #
# coverage / summary queries
# --------------------------------------------------------------------------- #

def coverage_summary(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Corpus coverage: date span, per-ticker coverage days, per-outlet counts."""
    total = con.execute("SELECT count(*) FROM articles").fetchone()[0]
    span = con.execute(
        "SELECT min(date), max(date) FROM articles WHERE date IS NOT NULL"
    ).fetchone()
    per_outlet = {
        str(outlet): int(n)
        for outlet, n in con.execute(
            "SELECT outlet, count(*) FROM articles GROUP BY outlet ORDER BY outlet"
        ).fetchall()
    }
    # tickers is a JSON array string; explode in Python (stdlib json, no extension).
    days_by_ticker: dict[str, set[str]] = {}
    for date, tickers in con.execute(
            "SELECT date, tickers FROM articles "
            "WHERE tickers IS NOT NULL AND tickers != '[]' AND date IS NOT NULL"
    ).fetchall():
        for t in json.loads(tickers):
            days_by_ticker.setdefault(t, set()).add(str(date))
    return {
        "articles_total": int(total),
        "date_span": [str(span[0]), str(span[1])] if span and span[0] else None,
        "per_outlet_articles": per_outlet,
        "per_ticker_coverage_days": {
            t: len(days) for t, days in sorted(days_by_ticker.items())},
    }


# --------------------------------------------------------------------------- #
# atomic writes (exports downstream tools read must never be half-written)
# --------------------------------------------------------------------------- #

def atomic_write(path: str | Path, data: str | bytes) -> Path:
    """Write ``data`` to ``path`` atomically: temp file + fsync + ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if isinstance(data, bytes) else "w"
    fd, tmp = tempfile.mkstemp(dir=str(path.parent),
                               prefix=f".{path.name}.tmp.")
    try:
        with os.fdopen(fd, mode, encoding=None if mode == "wb" else "utf-8",
                       newline=None if mode == "wb" else "") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path
