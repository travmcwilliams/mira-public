"""Immutable central-bank policy document store — MIRA DuckDB corpus.

Two tables in ``var/cb/cb_corpus.duckdb`` (NOT the demo ``acquire/db/app.duckdb`` —
same isolation pattern as news + macro events):

  * ``cb_documents`` — one row per scraped policy document, keyed by
    ``doc_id = sha1(bank|doc_type|url)``. Scrape-once immutability: insert is
    ``ON CONFLICT DO NOTHING`` (first write wins). Raw text and ``sha256`` of
    content never mutate after insert — re-scrape is a no-op for known docs.
  * ``cb_stamps`` — upgradeable *interpretation* layers keyed by
    ``(doc_id, stamp_type)``. Re-running a better diff / tagger UPSERTs the
    payload without touching the raw document — exact news-campaign
    scrape/interpret separation (tone re-score, ticker re-tag).

Doc types for Fed MVP: ``statement`` | ``minutes`` | ``press_conf``.
Banks: ``fed`` first; ``ecb`` / ``boe`` / ``boj`` follow the same schema later.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import duckdb

DEFAULT_DB = "var/cb/cb_corpus.duckdb"

DOC_TYPES = ("statement", "minutes", "press_conf")
STAMP_STATEMENT_DIFF = "statement_diff"
ALGORITHM_SENTENCE_DIFF_V1 = "sentence_diff_v1"

_DDL = """
CREATE TABLE IF NOT EXISTS cb_documents (
    doc_id        TEXT PRIMARY KEY,
    bank          TEXT NOT NULL,
    doc_type      TEXT NOT NULL,
    published_at  TIMESTAMP NOT NULL,
    url           TEXT NOT NULL,
    raw_text      TEXT NOT NULL,
    sha256        TEXT NOT NULL,
    scraped_at    TIMESTAMP DEFAULT current_timestamp
);

CREATE INDEX IF NOT EXISTS idx_cb_docs_bank_type_pub
    ON cb_documents (bank, doc_type, published_at);

CREATE INDEX IF NOT EXISTS idx_cb_docs_sha
    ON cb_documents (sha256);

CREATE TABLE IF NOT EXISTS cb_stamps (
    stamp_id      TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL,
    stamp_type    TEXT NOT NULL,
    payload       TEXT NOT NULL,
    algorithm     TEXT,
    stamped_at    TIMESTAMP DEFAULT current_timestamp,
    UNIQUE (doc_id, stamp_type)
);

CREATE INDEX IF NOT EXISTS idx_cb_stamps_doc
    ON cb_stamps (doc_id);
"""

_INSERT_DOC = """
INSERT INTO cb_documents (doc_id, bank, doc_type, published_at, url, raw_text, sha256)
VALUES (?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (doc_id) DO NOTHING
"""

_UPSERT_STAMP = """
INSERT INTO cb_stamps (stamp_id, doc_id, stamp_type, payload, algorithm, stamped_at)
VALUES (?, ?, ?, ?, ?, now())
ON CONFLICT (doc_id, stamp_type) DO UPDATE SET
    stamp_id   = excluded.stamp_id,
    payload    = excluded.payload,
    algorithm  = excluded.algorithm,
    stamped_at = excluded.stamped_at
"""

_REQUIRED_DOC = ("bank", "doc_type", "published_at", "url", "raw_text")


def open_db(db_path: str | Path = DEFAULT_DB) -> duckdb.DuckDBPyConnection:
    """Open (creating parents + schema if needed) the CB corpus DuckDB."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(_DDL)
    return con


def content_sha256(raw_text: str) -> str:
    """Hex sha256 of UTF-8 raw text — content integrity, not identity."""
    return hashlib.sha256((raw_text or "").encode("utf-8")).hexdigest()


def make_doc_id(bank: str, doc_type: str, url: str) -> str:
    """Stable identity: bank + type + canonical URL (independent of content)."""
    key = f"{bank.strip().lower()}|{doc_type.strip().lower()}|{(url or '').strip()}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def make_stamp_id(doc_id: str, stamp_type: str, algorithm: str | None = None) -> str:
    key = f"{doc_id}|{stamp_type}|{algorithm or ''}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# documents (immutable scrape layer)
# --------------------------------------------------------------------------- #

def insert_documents(
    con: duckdb.DuckDBPyConnection,
    rows: Iterable[Mapping[str, Any]],
) -> int:
    """Scrape-once insert. Returns count of *new* documents (not total input).

    Existing ``doc_id`` rows are left untouched — raw text never rewrites.
    """
    rows = list(rows)
    if not rows:
        return 0
    params: list[tuple[Any, ...]] = []
    for r in rows:
        missing = [k for k in _REQUIRED_DOC if k not in r or r[k] is None]
        if missing:
            raise ValueError(f"cb document missing required fields: {missing}")
        doc_type = str(r["doc_type"]).lower()
        if doc_type not in DOC_TYPES:
            raise ValueError(f"unknown doc_type {doc_type!r}; expected one of {DOC_TYPES}")
        bank = str(r["bank"]).lower()
        url = str(r["url"]).strip()
        raw = str(r["raw_text"])
        doc_id = r.get("doc_id") or make_doc_id(bank, doc_type, url)
        sha = r.get("sha256") or content_sha256(raw)
        params.append(
            (
                str(doc_id),
                bank,
                doc_type,
                str(r["published_at"]),
                url,
                raw,
                str(sha),
            )
        )
    before = con.execute("SELECT count(*) FROM cb_documents").fetchone()[0]
    con.executemany(_INSERT_DOC, params)
    after = con.execute("SELECT count(*) FROM cb_documents").fetchone()[0]
    return int(after - before)


def doc_count(con: duckdb.DuckDBPyConnection) -> int:
    return int(con.execute("SELECT count(*) FROM cb_documents").fetchone()[0])


def get_document(
    con: duckdb.DuckDBPyConnection,
    doc_id: str,
) -> dict[str, Any] | None:
    row = con.execute(
        "SELECT doc_id, bank, doc_type, published_at, url, raw_text, sha256, scraped_at "
        "FROM cb_documents WHERE doc_id = ?",
        [doc_id],
    ).fetchone()
    if not row:
        return None
    cols = (
        "doc_id", "bank", "doc_type", "published_at", "url",
        "raw_text", "sha256", "scraped_at",
    )
    return dict(zip(cols, row, strict=True))


def list_documents(
    con: duckdb.DuckDBPyConnection,
    *,
    bank: str | None = None,
    doc_type: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Documents newest-first. Omits full ``raw_text`` for list views (use get)."""
    clauses: list[str] = []
    args: list[Any] = []
    if bank is not None:
        clauses.append("bank = ?")
        args.append(bank.lower())
    if doc_type is not None:
        clauses.append("doc_type = ?")
        args.append(doc_type.lower())
    sql = (
        "SELECT doc_id, bank, doc_type, published_at, url, sha256, "
        "length(raw_text) AS text_len, scraped_at "
        "FROM cb_documents"
    )
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY published_at DESC, doc_type, bank"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    cols = (
        "doc_id", "bank", "doc_type", "published_at", "url",
        "sha256", "text_len", "scraped_at",
    )
    return [
        dict(zip(cols, row, strict=True))
        for row in con.execute(sql, args).fetchall()
    ]


def fetch_documents(
    con: duckdb.DuckDBPyConnection,
    *,
    bank: str | None = None,
    doc_type: str | None = None,
    order: str = "asc",
) -> list[dict[str, Any]]:
    """Full rows including raw_text — for diffing / export."""
    clauses: list[str] = []
    args: list[Any] = []
    if bank is not None:
        clauses.append("bank = ?")
        args.append(bank.lower())
    if doc_type is not None:
        clauses.append("doc_type = ?")
        args.append(doc_type.lower())
    direction = "ASC" if str(order).lower() != "desc" else "DESC"
    sql = (
        "SELECT doc_id, bank, doc_type, published_at, url, raw_text, sha256, scraped_at "
        "FROM cb_documents"
    )
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += f" ORDER BY published_at {direction}, doc_id"
    cols = (
        "doc_id", "bank", "doc_type", "published_at", "url",
        "raw_text", "sha256", "scraped_at",
    )
    return [
        dict(zip(cols, row, strict=True))
        for row in con.execute(sql, args).fetchall()
    ]


# --------------------------------------------------------------------------- #
# stamps (upgradeable interpretation layer)
# --------------------------------------------------------------------------- #

def upsert_stamp(
    con: duckdb.DuckDBPyConnection,
    *,
    doc_id: str,
    stamp_type: str,
    payload: Mapping[str, Any] | str,
    algorithm: str | None = None,
) -> str:
    """Write or upgrade one interpretation stamp. Returns stamp_id.

    Never mutates ``cb_documents``. Re-running with a better algorithm replaces
    the payload for the same ``(doc_id, stamp_type)``.
    """
    if isinstance(payload, str):
        body = payload
    else:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    sid = make_stamp_id(doc_id, stamp_type, algorithm)
    con.execute(_UPSERT_STAMP, [sid, doc_id, stamp_type, body, algorithm])
    return sid


def get_stamp(
    con: duckdb.DuckDBPyConnection,
    doc_id: str,
    stamp_type: str,
) -> dict[str, Any] | None:
    row = con.execute(
        "SELECT stamp_id, doc_id, stamp_type, payload, algorithm, stamped_at "
        "FROM cb_stamps WHERE doc_id = ? AND stamp_type = ?",
        [doc_id, stamp_type],
    ).fetchone()
    if not row:
        return None
    out = {
        "stamp_id": row[0],
        "doc_id": row[1],
        "stamp_type": row[2],
        "payload": row[3],
        "algorithm": row[4],
        "stamped_at": row[5],
    }
    try:
        out["payload_obj"] = json.loads(out["payload"])
    except (TypeError, json.JSONDecodeError):
        out["payload_obj"] = None
    return out


def list_stamps(
    con: duckdb.DuckDBPyConnection,
    *,
    doc_id: str | None = None,
    stamp_type: str | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    args: list[Any] = []
    if doc_id is not None:
        clauses.append("doc_id = ?")
        args.append(doc_id)
    if stamp_type is not None:
        clauses.append("stamp_type = ?")
        args.append(stamp_type)
    sql = (
        "SELECT stamp_id, doc_id, stamp_type, payload, algorithm, stamped_at "
        "FROM cb_stamps"
    )
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY stamped_at DESC"
    cols = ("stamp_id", "doc_id", "stamp_type", "payload", "algorithm", "stamped_at")
    results = []
    for row in con.execute(sql, args).fetchall():
        d = dict(zip(cols, row, strict=True))
        try:
            d["payload_obj"] = json.loads(d["payload"])
        except (TypeError, json.JSONDecodeError):
            d["payload_obj"] = None
        results.append(d)
    return results


# --------------------------------------------------------------------------- #
# statement diff (interpretation stamp — never mutates raw)
# --------------------------------------------------------------------------- #

def normalize_text(text: str) -> str:
    """Collapse whitespace; strip; keep sentence punctuation."""
    import re

    t = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def split_sentences(text: str) -> list[str]:
    """Lightweight sentence splitter for FOMC prose (no NLP dep).

    Splits on ``. `` / ``? `` / ``! `` boundaries; keeps the terminator on the
    sentence. Filters empty / single-char noise.
    """
    import re

    norm = normalize_text(text)
    if not norm:
        return []
    # Split while keeping delimiters attached to the left piece.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(0-9])", norm)
    out: list[str] = []
    for p in parts:
        s = " ".join(p.split()).strip()
        if len(s) > 1:
            out.append(s)
    return out


def sentence_diff(prev_text: str, curr_text: str) -> dict[str, Any]:
    """Normalized sentence-level diff between consecutive statements.

    Returns ``added`` / ``removed`` sentence lists plus counts. Order-stable:
    sentences compared as sets of exact normalized strings (not fuzzy).
    """
    prev_s = split_sentences(prev_text)
    curr_s = split_sentences(curr_text)
    prev_set = set(prev_s)
    curr_set = set(curr_s)
    # Preserve document order in the result lists.
    added = [s for s in curr_s if s not in prev_set]
    removed = [s for s in prev_s if s not in curr_set]
    return {
        "added": added,
        "removed": removed,
        "n_added": len(added),
        "n_removed": len(removed),
        "n_prev_sentences": len(prev_s),
        "n_curr_sentences": len(curr_s),
        "n_unchanged": len(prev_set & curr_set),
    }


def stamp_statement_diffs(
    con: duckdb.DuckDBPyConnection,
    *,
    bank: str = "fed",
    algorithm: str = ALGORITHM_SENTENCE_DIFF_V1,
) -> int:
    """Diff consecutive ``statement`` docs for ``bank``; write upgradeable stamps.

    Stamp lands on the *newer* document with payload referencing the prior
    ``doc_id``. Returns number of stamps written (including upgrades).
    """
    docs = fetch_documents(con, bank=bank, doc_type="statement", order="asc")
    if len(docs) < 2:
        return 0
    n = 0
    for prev, curr in zip(docs, docs[1:]):
        diff = sentence_diff(str(prev["raw_text"]), str(curr["raw_text"]))
        payload = {
            "prev_doc_id": prev["doc_id"],
            "prev_published_at": str(prev["published_at"]),
            "curr_doc_id": curr["doc_id"],
            "curr_published_at": str(curr["published_at"]),
            "bank": bank,
            **diff,
        }
        upsert_stamp(
            con,
            doc_id=str(curr["doc_id"]),
            stamp_type=STAMP_STATEMENT_DIFF,
            payload=payload,
            algorithm=algorithm,
        )
        n += 1
    return n


def latest_statement_diff(
    con: duckdb.DuckDBPyConnection,
    *,
    bank: str = "fed",
) -> dict[str, Any] | None:
    """Most recent statement_diff stamp for ``bank`` (by document published_at)."""
    docs = list_documents(con, bank=bank, doc_type="statement", limit=5)
    for d in docs:
        st = get_stamp(con, str(d["doc_id"]), STAMP_STATEMENT_DIFF)
        if st is not None:
            st["document"] = d
            return st
    return None


# --------------------------------------------------------------------------- #
# events fabric bridge (policy release → events row)
# --------------------------------------------------------------------------- #

# Map CB doc_type → events.event_type (first-class fabric types).
DOC_TYPE_TO_EVENT: dict[str, str] = {
    "statement": "cb_statement",
    "minutes": "cb_minutes",
    "press_conf": "cb_press_conf",
}

EVENTS_SOURCE = "cb_corpus"


def documents_to_event_rows(
    docs: Sequence[Mapping[str, Any]],
    *,
    country: str = "US",
) -> list[dict[str, Any]]:
    """Convert corpus docs into append-only events-store rows.

    ``release_datetime`` uses the document's ``published_at``. Calendar-only
    (no actual/consensus). Joinable through ``core/timejoin`` via the ISO
    ``date`` column ``events.store.fetch_events`` attaches.
    """
    # Local import keeps cb.store usable when events package is not on path yet
    # (tests that only exercise immutability).
    from events import store as events_store

    out: list[dict[str, Any]] = []
    for d in docs:
        doc_type = str(d["doc_type"]).lower()
        event_type = DOC_TYPE_TO_EVENT.get(doc_type)
        if not event_type:
            continue
        pub = str(d["published_at"])
        # Normalize to "YYYY-MM-DD HH:MM:SS" when only a date is present.
        if "T" in pub:
            release_dt = pub.replace("T", " ")[:19]
        elif len(pub) == 10:
            release_dt = f"{pub} 00:00:00"
        else:
            release_dt = pub[:19]
        bank = str(d.get("bank", "fed")).lower()
        out.append(
            {
                "event_id": events_store.event_id(
                    EVENTS_SOURCE, event_type, country, release_dt
                ),
                "event_type": event_type,
                "release_datetime": release_dt,
                "country": country,
                "actual": None,
                "consensus": None,
                "previous": None,
                "surprise": None,
                "source": EVENTS_SOURCE,
                "asset_classes": ["rates", "equities", "fx"],
                "revision": 0,
                # provenance breadcrumb for readers (not a store column — stripped)
                "_doc_id": d.get("doc_id"),
                "_bank": bank,
            }
        )
    return out


def wire_docs_to_events(
    docs: Sequence[Mapping[str, Any]],
    events_con: duckdb.DuckDBPyConnection,
    *,
    country: str = "US",
) -> int:
    """Idempotently ingest policy releases into the macro-events store."""
    from events import store as events_store

    rows = documents_to_event_rows(docs, country=country)
    # Strip private provenance keys before ingest.
    clean = [
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in rows
    ]
    return events_store.ingest_events(events_con, clean)
