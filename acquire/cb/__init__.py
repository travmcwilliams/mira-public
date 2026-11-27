"""Central-bank policy corpus — immutable docs + upgradeable stamps + events.

Fed MVP first (FOMC statements / minutes); ECB / BoE / BoJ follow the same
schema. Public surface mirrors the macro package:

    from cb.store import open_db, insert_documents, stamp_statement_diffs
    from cb.fomc import scrape_fomc
"""

from __future__ import annotations

__all__ = [
    "DEFAULT_DB",
    "DOC_TYPES",
    "STAMP_STATEMENT_DIFF",
    "fetch_documents",
    "insert_documents",
    "list_documents",
    "open_db",
    "scrape_fomc",
    "stamp_statement_diffs",
    "wire_docs_to_events",
]

from .fomc import scrape_fomc
from .store import (
    DEFAULT_DB,
    DOC_TYPES,
    STAMP_STATEMENT_DIFF,
    fetch_documents,
    insert_documents,
    list_documents,
    open_db,
    stamp_statement_diffs,
    wire_docs_to_events,
)
