"""Offline tests for the central-bank policy corpus (Fed MVP).

Coverage:
  * store immutability (scrape-once docs; upgradeable stamps)
  * FOMC scraper fixtures (calendar + document HTML, no network)
  * statement sentence-diff correctness
  * events-store wiring (cb_statement / cb_minutes)
  * CLI backfill / list / diff (mocked scrape)

No network: transport seam + tmp DuckDB only.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("duckdb")

ROOT = Path(__file__).resolve().parents[1]
_ACQUIRE = ROOT / "acquire"
for p in (str(ROOT), str(_ACQUIRE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cb import fomc  # noqa: E402
from cb.store import (  # noqa: E402
    STAMP_STATEMENT_DIFF,
    content_sha256,
    doc_count,
    documents_to_event_rows,
    fetch_documents,
    get_document,
    get_stamp,
    insert_documents,
    latest_statement_diff,
    list_documents,
    make_doc_id,
    open_db,
    sentence_diff,
    split_sentences,
    stamp_statement_diffs,
    upsert_stamp,
    wire_docs_to_events,
)
from events import store as events_store  # noqa: E402

import mira_cli  # noqa: E402

# --------------------------------------------------------------------------- #
# fixtures (calendar + document HTML shapes matching federalreserve.gov)
# --------------------------------------------------------------------------- #

CALENDAR_HTML = """
<html><head><title>The Fed - Meeting calendars and information</title></head>
<body>
<div id="content">
  <h4>2024 FOMC Meetings</h4>
  <p><strong>January</strong> 30-31</p>
  <p><strong>Statement:</strong>
    <a href="/newsevents/pressreleases/monetary20240131a.htm">HTML</a>
    <a href="/monetarypolicy/files/monetary20240131a1.pdf">PDF</a>
    <a href="/newsevents/pressreleases/monetary20240131a1.htm">Implementation Note</a>
  </p>
  <p><a href="/monetarypolicy/fomcpresconf20240131.htm">Press Conference</a></p>
  <p><strong>Minutes:</strong>
    <a href="/monetarypolicy/fomcminutes20240131.htm">HTML</a>
    (Released February 21, 2024)
  </p>

  <p><strong>March</strong> 19-20</p>
  <p><strong>Statement:</strong>
    <a href="/newsevents/pressreleases/monetary20240320a.htm">HTML</a>
  </p>
  <p><strong>Minutes:</strong>
    <a href="/monetarypolicy/fomcminutes20240320.htm">HTML</a>
    (Released April 10, 2024)
  </p>
</div>
</body></html>
"""

STMT_JAN = """
<html><body><div id="article">
<h3>Federal Reserve issues FOMC statement</h3>
<p>The Federal Open Market Committee decided to maintain the target range
for the federal funds rate at 5-1/4 to 5-1/2 percent.</p>
<p>The Committee judges that the risks to achieving its employment and
inflation goals are moving into better balance.</p>
<p>In support of its goals, the Committee will continue reducing its holdings
of Treasury securities and agency debt.</p>
</div></body></html>
"""

STMT_MAR = """
<html><body><div id="article">
<h3>Federal Reserve issues FOMC statement</h3>
<p>The Federal Open Market Committee decided to maintain the target range
for the federal funds rate at 5-1/4 to 5-1/2 percent.</p>
<p>Inflation has eased over the past year but remains elevated.</p>
<p>In support of its goals, the Committee will continue reducing its holdings
of Treasury securities and agency debt.</p>
<p>The Committee is strongly committed to returning inflation to its 2 percent objective.</p>
</div></body></html>
"""

MINUTES_JAN = """
<html><body><main>
<h3>Minutes of the Federal Open Market Committee</h3>
<p>A joint meeting of the Federal Open Market Committee and the Board was held.</p>
<p>Participants judged that the labor market remained strong.</p>
</main></body></html>
"""

MINUTES_MAR = """
<html><body><main>
<h3>Minutes of the Federal Open Market Committee</h3>
<p>A joint meeting of the Federal Open Market Committee and the Board was held.</p>
<p>Participants noted ongoing progress on inflation.</p>
</main></body></html>
"""

_FIXTURE_BODIES = {
    "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm": CALENDAR_HTML,
    "https://www.federalreserve.gov/newsevents/pressreleases/monetary20240131a.htm": STMT_JAN,
    "https://www.federalreserve.gov/newsevents/pressreleases/monetary20240320a.htm": STMT_MAR,
    "https://www.federalreserve.gov/monetarypolicy/fomcminutes20240131.htm": MINUTES_JAN,
    "https://www.federalreserve.gov/monetarypolicy/fomcminutes20240320.htm": MINUTES_MAR,
    # press conf page (minimal) — only if requested
    "https://www.federalreserve.gov/monetarypolicy/fomcpresconf20240131.htm":
        "<html><body><div id='content'>Press conference transcript placeholder.</div></body></html>",
}


def fixture_transport(url: str) -> str:
    if url not in _FIXTURE_BODIES:
        raise AssertionError(f"unexpected URL in offline test: {url}")
    return _FIXTURE_BODIES[url]


@pytest.fixture
def con(tmp_path):
    c = open_db(tmp_path / "cb.duckdb")
    yield c
    c.close()


@pytest.fixture
def events_con(tmp_path):
    c = events_store.open_db(tmp_path / "events.duckdb")
    yield c
    c.close()


# --------------------------------------------------------------------------- #
# store immutability
# --------------------------------------------------------------------------- #

def _doc(bank="fed", doc_type="statement", published_at="2024-01-31 14:00:00",
         url="https://www.federalreserve.gov/newsevents/pressreleases/monetary20240131a.htm",
         raw_text="Hello world. Second sentence."):
    return {
        "bank": bank,
        "doc_type": doc_type,
        "published_at": published_at,
        "url": url,
        "raw_text": raw_text,
    }


def test_insert_idempotent_immutable(con):
    row = _doc()
    assert insert_documents(con, [row]) == 1
    assert doc_count(con) == 1
    # Re-insert with *different* raw_text must NOT overwrite.
    mutated = {**row, "raw_text": "TOTALLY DIFFERENT TEXT"}
    assert insert_documents(con, [mutated]) == 0
    assert doc_count(con) == 1
    stored = get_document(con, make_doc_id("fed", "statement", row["url"]))
    assert stored is not None
    assert stored["raw_text"] == "Hello world. Second sentence."
    assert stored["sha256"] == content_sha256("Hello world. Second sentence.")


def test_insert_rejects_bad_doc_type(con):
    with pytest.raises(ValueError, match="unknown doc_type"):
        insert_documents(con, [_doc(doc_type="speech")])


def test_insert_rejects_missing_fields(con):
    with pytest.raises(ValueError, match="missing required"):
        insert_documents(con, [{"bank": "fed", "doc_type": "statement"}])


def test_stamps_upgradeable_without_touching_raw(con):
    row = _doc()
    insert_documents(con, [row])
    did = make_doc_id("fed", "statement", row["url"])
    raw_before = get_document(con, did)["raw_text"]

    upsert_stamp(
        con, doc_id=did, stamp_type=STAMP_STATEMENT_DIFF,
        payload={"n_added": 1, "added": ["x"], "removed": []},
        algorithm="sentence_diff_v1",
    )
    st1 = get_stamp(con, did, STAMP_STATEMENT_DIFF)
    assert st1 is not None
    assert st1["payload_obj"]["n_added"] == 1

    # Upgrade interpretation
    upsert_stamp(
        con, doc_id=did, stamp_type=STAMP_STATEMENT_DIFF,
        payload={"n_added": 3, "added": ["a", "b", "c"], "removed": ["z"]},
        algorithm="sentence_diff_v2",
    )
    st2 = get_stamp(con, did, STAMP_STATEMENT_DIFF)
    assert st2["payload_obj"]["n_added"] == 3
    assert st2["algorithm"] == "sentence_diff_v2"
    # Raw document unchanged
    assert get_document(con, did)["raw_text"] == raw_before


def test_list_documents_omits_raw(con):
    insert_documents(con, [_doc(), _doc(
        url="https://www.federalreserve.gov/monetarypolicy/fomcminutes20240131.htm",
        doc_type="minutes",
        published_at="2024-02-21 14:00:00",
        raw_text="Minutes body text here.",
    )])
    rows = list_documents(con, bank="fed")
    assert len(rows) == 2
    assert "raw_text" not in rows[0]
    assert rows[0]["text_len"] > 0


# --------------------------------------------------------------------------- #
# sentence diff
# --------------------------------------------------------------------------- #

def test_split_sentences_basic():
    sents = split_sentences(
        "Inflation has eased. Risks are balanced. The Committee will continue."
    )
    assert len(sents) == 3
    assert sents[0].startswith("Inflation")


def test_sentence_diff_added_removed():
    prev = (
        "The Committee decided to maintain the target range. "
        "Risks are moving into better balance. "
        "Holdings will continue to be reduced."
    )
    curr = (
        "The Committee decided to maintain the target range. "
        "Inflation remains elevated. "
        "Holdings will continue to be reduced. "
        "The Committee is committed to 2 percent inflation."
    )
    d = sentence_diff(prev, curr)
    assert d["n_removed"] == 1
    assert any("better balance" in s for s in d["removed"])
    assert d["n_added"] == 2
    assert any("elevated" in s for s in d["added"])
    assert any("2 percent" in s for s in d["added"])
    assert d["n_unchanged"] == 2


def test_stamp_statement_diffs_pair(con):
    insert_documents(
        con,
        [
            _doc(
                url="https://example/s1.htm",
                published_at="2024-01-31 14:00:00",
                raw_text="Alpha stays. Bravo leaves. Charlie stays.",
            ),
            _doc(
                url="https://example/s2.htm",
                published_at="2024-03-20 14:00:00",
                raw_text="Alpha stays. Delta arrives. Charlie stays.",
            ),
        ],
    )
    n = stamp_statement_diffs(con, bank="fed")
    assert n == 1
    latest = latest_statement_diff(con, bank="fed")
    assert latest is not None
    payload = latest["payload_obj"]
    assert any("Delta" in s for s in payload["added"])
    assert any("Bravo" in s for s in payload["removed"])
    assert payload["prev_doc_id"] == make_doc_id(
        "fed", "statement", "https://example/s1.htm"
    )


# --------------------------------------------------------------------------- #
# FOMC scraper (fixture transport)
# --------------------------------------------------------------------------- #

def test_parse_calendar_links():
    links = fomc.parse_calendar_links(CALENDAR_HTML)
    types = {(ln.doc_type, ln.meeting_date) for ln in links}
    assert ("statement", "2024-01-31") in types
    assert ("statement", "2024-03-20") in types
    assert ("minutes", "2024-01-31") in types
    assert ("minutes", "2024-03-20") in types
    assert ("press_conf", "2024-01-31") in types
    # Implementation note (a1) must NOT be treated as a statement.
    urls = [ln.url for ln in links if ln.doc_type == "statement"]
    assert all(u.endswith("a.htm") for u in urls)
    assert not any("a1.htm" in u for u in urls)
    # Minutes published_at prefers explicit Released date.
    mins = next(ln for ln in links if ln.doc_type == "minutes" and ln.meeting_date == "2024-01-31")
    assert mins.published_at.startswith("2024-02-21")


def test_extract_document_text():
    text = fomc.extract_document_text(STMT_JAN)
    assert "federal funds rate" in text.lower()
    assert "script" not in text.lower()


def test_scrape_fomc_offline():
    rows = fomc.scrape_fomc(
        transport=fixture_transport,
        doc_types=("statement", "minutes"),
    )
    assert len(rows) == 4  # 2 statements + 2 minutes
    assert {r["doc_type"] for r in rows} == {"statement", "minutes"}
    assert all(r["bank"] == "fed" for r in rows)
    assert all(r["raw_text"] for r in rows)
    # Window filter
    rows_win = fomc.scrape_fomc(
        transport=fixture_transport,
        doc_types=("statement",),
        start="2024-03-01",
        end="2024-03-31",
    )
    assert len(rows_win) == 1
    assert "20240320" in rows_win[0]["url"]


def test_scrape_into_store_and_events(con, events_con):
    rows = fomc.scrape_fomc(transport=fixture_transport, doc_types=("statement", "minutes"))
    new = insert_documents(con, rows)
    assert new == 4
    assert insert_documents(con, rows) == 0  # idempotent

    stamped = stamp_statement_diffs(con, bank="fed")
    assert stamped == 1  # two statements → one diff

    wired = wire_docs_to_events(
        fetch_documents(con, bank="fed"),
        events_con,
        country="US",
    )
    assert wired == 4
    # replay is no-op
    assert wire_docs_to_events(fetch_documents(con, bank="fed"), events_con) == 0

    counts = events_store.event_counts(events_con)
    assert counts.get("cb_statement") == 2
    assert counts.get("cb_minutes") == 2

    df = events_store.fetch_events(events_con, event_type="cb_statement", country="US")
    assert len(df) == 2
    assert set(df["date"].tolist())  # ISO dates present for timejoin


def test_documents_to_event_rows_types():
    rows = documents_to_event_rows(
        [
            {
                "doc_id": "x",
                "bank": "fed",
                "doc_type": "statement",
                "published_at": "2024-01-31T14:00:00",
            },
            {
                "doc_id": "y",
                "bank": "fed",
                "doc_type": "minutes",
                "published_at": "2024-02-21 14:00:00",
            },
        ]
    )
    assert rows[0]["event_type"] == "cb_statement"
    assert rows[0]["release_datetime"].startswith("2024-01-31")
    assert rows[0]["country"] == "US"
    assert rows[0]["source"] == "cb_corpus"
    assert rows[1]["event_type"] == "cb_minutes"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def test_cb_list_empty(tmp_path, capsys):
    db = tmp_path / "cb.duckdb"
    rc = mira_cli.main(["cb", "list", "--db", str(db)])
    assert rc == 0
    assert "no CB documents" in capsys.readouterr().out


def test_cb_backfill_list_diff_mocked(tmp_path, capsys):
    db = tmp_path / "cb.duckdb"
    edb = tmp_path / "ev.duckdb"
    rows = fomc.scrape_fomc(transport=fixture_transport, doc_types=("statement", "minutes"))
    with patch.object(fomc, "scrape_fomc", return_value=rows):
        # cmd_cb imports scrape_fomc inside the function — patch where it's used
        with patch("cb.fomc.scrape_fomc", return_value=rows):
            rc = mira_cli.main(
                [
                    "cb", "backfill",
                    "--bank", "fed",
                    "--db", str(db),
                    "--events-db", str(edb),
                ]
            )
    assert rc == 0
    out = capsys.readouterr().out
    assert "inserted 4" in out
    assert "events new=4" in out

    rc = mira_cli.main(["cb", "list", "--db", str(db), "--bank", "fed"])
    assert rc == 0
    listed = capsys.readouterr().out
    assert "statement" in listed
    assert "minutes" in listed

    rc = mira_cli.main(["cb", "diff", "--latest", "--db", str(db), "--bank", "fed"])
    assert rc == 0
    diff_out = capsys.readouterr().out
    assert "statement_diff" in diff_out or "cb diff" in diff_out
    assert "+" in diff_out or "n_added" in diff_out or "sentences" in diff_out

    # Events landed
    econ = events_store.open_db(edb)
    try:
        assert events_store.event_counts(econ)["cb_statement"] == 2
    finally:
        econ.close()


def test_cb_backfill_unknown_bank(tmp_path, capsys):
    rc = mira_cli.main(
        ["cb", "backfill", "--bank", "ecb", "--db", str(tmp_path / "x.duckdb")]
    )
    assert rc == 1
    assert "not yet implemented" in capsys.readouterr().err
