"""News-campaign status loader — pure, file-first, lock-tolerant. No Streamlit.

The campaign CLI (scripts/news_campaign.py) writes ``var/news_campaign/
manifest.json`` atomically after EVERY invocation, so the manifest is the
authoritative progress contract and is always safe to read. The DuckDB article
store is single-writer: while a CLI scrape/score holds it, ``duckdb.connect``
raises — ``try_db_stats`` returns None then, and callers fall back to the
manifest. Deliberately does NOT use ``acquire/news/store.open_db`` (it runs
CREATE-TABLE DDL on connect — not a read path).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN_DIR = _REPO_ROOT / "var" / "news_campaign"
DEFAULT_EXPORT_DIR = _REPO_ROOT / "data" / "news_campaign"


def load_campaign_status(campaign_dir: str | Path | None = None,
                         export_dir: str | Path | None = None,
                         *, max_runs: int = 25) -> dict[str, Any]:
    """Read manifest + runs history + export files. Never raises."""
    cdir = Path(campaign_dir) if campaign_dir else DEFAULT_CAMPAIGN_DIR
    edir = Path(export_dir) if export_dir else DEFAULT_EXPORT_DIR

    manifest: dict[str, Any] | None = None
    try:
        manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        pass

    runs: list[dict[str, Any]] = []
    try:
        for line in (cdir / "runs.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                runs.append(json.loads(line))
            except Exception:
                continue  # tolerate a torn/garbled line
    except Exception:
        pass
    runs = list(reversed(runs))[:max_runs]  # newest first

    # Exports: whatever exists in the export dir, plus manifest-named paths
    # (manifest stores Windows separators — Path() normalizes).
    export_files: dict[str, Path] = {}
    if edir.is_dir():
        for p in sorted(edir.iterdir()):
            if p.suffix.lower() in (".csv", ".json") and p.is_file():
                export_files[p.name] = p
    for key, raw in ((manifest or {}).get("exports") or {}).items():
        try:
            p = Path(str(raw))
            if not p.is_absolute():
                p = _REPO_ROOT / p
            if p.is_file():
                export_files.setdefault(p.name, p)
        except Exception:
            continue

    return {
        "campaign_dir": cdir,
        "manifest": manifest,
        "runs": runs,
        "export_files": export_files,
        "db_path": cdir / "news_articles.duckdb",
    }


def try_db_stats(db_path: str | Path) -> dict[str, Any] | None:
    """Optional live stats; None when the DB is locked/missing/duckdb absent."""
    path = Path(db_path)
    if not path.exists():
        return None
    try:
        import duckdb

        con = duckdb.connect(str(path), read_only=True)
        try:
            articles, dmin, dmax = con.execute(
                "SELECT count(*), min(date), max(date) FROM articles").fetchone()
            chunks = dict(con.execute(
                "SELECT status, count(*) FROM chunks GROUP BY status").fetchall())
            unscored = con.execute(
                "SELECT count(*) FROM articles WHERE tone_finbert IS NULL"
            ).fetchone()[0]
        finally:
            con.close()
        return {
            "articles": int(articles),
            "date_min": str(dmin) if dmin else None,
            "date_max": str(dmax) if dmax else None,
            "chunks": {str(k): int(v) for k, v in chunks.items()},
            "unscored_finbert": int(unscored),
        }
    except Exception:
        return None  # locked by a running campaign, or duckdb unavailable
