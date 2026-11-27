"""Long-run news campaign: chunked, checkpointed, resumable Wayback backfill.

The one-shot ``backfill.py`` orchestration doesn't survive a multi-week scrape,
so the campaign splits the work into (outlet x month) chunks checkpointed in a
dedicated DuckDB (``store.py``) and runs as five idempotent, time-budgeted
stages — each invocation does a bounded slice and stops cleanly:

    plan   -> seed the chunks table from outlets.json (clipped by active_range)
    scrape -> per pending chunk: CDX -> snapshots -> parse -> dedup-upsert
              (network-bound; polite; lexicon tone stamped inline for free)
    score  -> batch-FinBERT the unscored articles (compute-bound, no network)
    retag  -> re-run ticker matching store-wide (map upgrades, no re-scrape)
    export -> DuckDB -> atomic CSVs (market + per-ticker) + coverage.json
    status -> refresh + print the manifest
    run    -> plan-if-needed -> scrape -> score -> export -> manifest

Scrape and score are separate stages on purpose: tone can be re-run with a
better model later without re-scraping, and an OMLi producer round (1h timeout)
is never split between network politeness and model inference unpredictably.

Every invocation — any verb, success or failure — ends by atomically writing
``var/news_campaign/manifest.json`` (the machine-readable progress contract an
OMLi conversation round reads) and printing its absolute path as the final
stdout line.

    python scripts/news_campaign.py plan --outlets core
    python scripts/news_campaign.py run  --time-budget-s 3000
"""

from __future__ import annotations

import argparse
import calendar
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from . import store
from .backfill import aggregate_daily, norm_title
from .entities import TickerMatcher, load_ticker_map
from .parse import parse_feed
from .tone import FinbertToneScorer, LexiconToneScorer
from .wayback import Wayback

DEFAULT_OUTLETS_JSON = Path(__file__).resolve().parent / "outlets.json"
# Registry-adjacent wide ticker map (ticker,name CSV — see entities.load_ticker_map).
# When present it becomes the default matcher for scrape AND retag, so OMLi
# producer sessions pick it up without any flag changes. Data, not code.
DEFAULT_TICKER_MAP = Path(__file__).resolve().parent / "ticker_map.csv"
CAMPAIGN_DIR = Path("var/news_campaign")
EXPORT_DIR = Path("data/news_campaign")
FINBERT_MODEL_TAG = "ProsusAI/finbert@transformers5"

# Consecutive chunk-level network failures before the circuit breaker trips.
# Each chunk already retries every request with exponential backoff, so three
# chunks failing back-to-back means archive.org is refusing us — stop politely.
FAILURE_STREAK_LIMIT = 3


# --------------------------------------------------------------------------- #
# outlets registry (data, not code)
# --------------------------------------------------------------------------- #

SUPPORTED_MODES = ("wayback", "live")


def load_outlets(path: str | Path | None = None) -> dict[str, Any]:
    """Load + validate outlets.json.

    ``mode: wayback`` needs nothing extra. ``mode: live`` is permitted ONLY when the
    outlet declares a ``policy`` block, because live collection then routes through the
    OMLi governed fetch path (``acquire.news.fetch_bridge``), which honors robots.txt
    fail-closed and enforces the per-source budget and ToS-freshness gate.

    The block is validated here, at load time, rather than at first fetch: an outlet that
    cannot be fetched legitimately should fail when the registry is read, not halfway
    through a campaign.
    """
    cfg = json.loads(Path(path or DEFAULT_OUTLETS_JSON).read_text(encoding="utf-8"))
    outlets = cfg.get("outlets")
    if not isinstance(outlets, dict) or not outlets:
        raise ValueError("outlets.json: 'outlets' must be a non-empty mapping")
    for name, spec in outlets.items():
        feeds = spec.get("feeds")
        if not isinstance(feeds, list) or not all(isinstance(f, str) and f for f in feeds):
            raise ValueError(f"outlets.json: outlet {name!r} needs a non-empty 'feeds' list")
        mode = spec.get("mode", "wayback")
        if mode not in SUPPORTED_MODES:
            raise ValueError(
                f"outlets.json: outlet {name!r} has mode {mode!r} — expected one of "
                f"{list(SUPPORTED_MODES)}")
        if mode == "live":
            # Import lazily and validate the policy block WITHOUT reaching for the hub:
            # reading the registry must not require OMLi to be resolvable (it is not on a
            # CI runner). Constructing the actual FetchPolicy — which needs the hub —
            # happens at fetch time (fetch_bridge.build_policy / fetch_live).
            from acquire.news.fetch_bridge import validate_policy_block
            validate_policy_block(name, spec)   # raises with the specific missing field
        if not isinstance(spec.get("priority", 1), int):
            raise ValueError(f"outlets.json: outlet {name!r} priority must be an int")
    return cfg


def select_outlets(cfg: dict[str, Any], selector: str) -> dict[str, Any]:
    """``core`` -> priority 1 | ``all`` -> everything | comma list of names."""
    outlets = cfg["outlets"]
    sel = (selector or "core").strip().lower()
    if sel == "all":
        return dict(outlets)
    if sel == "core":
        return {k: v for k, v in outlets.items() if v.get("priority", 1) == 1}
    names = [s.strip() for s in selector.split(",") if s.strip()]
    unknown = [n for n in names if n not in outlets]
    if unknown:
        raise ValueError(f"unknown outlet(s) {unknown}; known: {sorted(outlets)}")
    return {n: outlets[n] for n in names}


# --------------------------------------------------------------------------- #
# plan
# --------------------------------------------------------------------------- #

def month_range(start: str, end: str) -> list[str]:
    """Inclusive list of YYYY-MM months between two YYYY-MM-DD dates."""
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    if s > e:
        raise ValueError(f"start {start} after end {end}")
    months, y, m = [], s.year, s.month
    while (y, m) <= (e.year, e.month):
        months.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def _month_bounds(month: str) -> tuple[str, str]:
    y, m = int(month[:4]), int(month[5:7])
    return f"{month}-01", f"{month}-{calendar.monthrange(y, m)[1]:02d}"


def plan_chunks(cfg: dict[str, Any], con, *, selector: str = "core",
                start: str | None = None, end: str | None = None) -> int:
    """Seed (outlet x month) chunks, clipped by each outlet's active_range."""
    window = cfg.get("window", {})
    start = start or window.get("start")
    end = end or window.get("end")
    if not start or not end:
        raise ValueError("no campaign window: pass --start/--end or set window in outlets.json")
    pairs: list[tuple[str, str]] = []
    for name, spec in select_outlets(cfg, selector).items():
        a_start, a_end = (spec.get("active_range") or [None, None])[:2]
        o_start = max(start, a_start) if a_start else start
        o_end = min(end, a_end) if a_end else end
        if o_start > o_end:
            continue
        pairs.extend((name, month) for month in month_range(o_start, o_end))
    return store.seed_chunks(con, pairs)


def probe_outlets(cfg: dict[str, Any], *, selector: str, cache_dir: str | Path,
                  min_interval: float) -> dict[str, dict[str, int]]:
    """CDX-probe snapshot density per outlet-year (promotion evidence)."""
    window = cfg.get("window", {})
    years = range(int(window["start"][:4]), int(window["end"][:4]) + 1)
    wb = Wayback(cache_dir, min_interval_s=min_interval)
    density: dict[str, dict[str, int]] = {}
    for name, spec in select_outlets(cfg, selector).items():
        per_year: dict[str, int] = {}
        for year in years:
            n = 0
            for feed in spec["feeds"]:
                # Fault-tolerant per request: archive.org flakes on long probe
                # runs, and one timeout must not void 80 outlets of evidence.
                try:
                    n += len(wb.cdx_snapshots(feed, f"{year}-01-01", f"{year}-12-31"))
                except (requests.RequestException, OSError) as exc:
                    print(f"[probe] {name} {year}: {type(exc).__name__} — counted 0",
                          file=sys.stderr)
            per_year[str(year)] = n
        density[name] = per_year
        print(f"[probe] {name}: {per_year}", file=sys.stderr)
    return density


def _resolve_ticker_map(arg: str | None) -> str | None:
    """Explicit --ticker-map wins; else the registry-adjacent ticker_map.csv."""
    if arg:
        return arg
    return str(DEFAULT_TICKER_MAP) if DEFAULT_TICKER_MAP.exists() else None


# --------------------------------------------------------------------------- #
# scrape
# --------------------------------------------------------------------------- #

def scrape_chunk(chunk: dict[str, str], spec: dict[str, Any], wb: Wayback,
                 matcher: TickerMatcher, lex: LexiconToneScorer, con) -> dict[str, int]:
    """Scrape one (outlet x month) chunk into the article store, transactionally."""
    outlet, month = chunk["outlet"], chunk["month"]
    m_start, m_end = _month_bounds(month)
    seen: dict[str, dict[str, Any]] = {}
    snapshots_seen = snapshots_parsed = 0

    for feed in spec["feeds"]:
        for snap in wb.cdx_snapshots(feed, m_start, m_end):
            snapshots_seen += 1
            raw = wb.fetch_snapshot_raw(snap)
            if not raw:
                continue
            heads = parse_feed(raw, outlet)
            if heads:
                snapshots_parsed += 1
            for h in heads:
                if h.published is None:
                    continue  # undated headlines can't join a daily series
                aid = store.article_id(outlet, norm_title(h.title))
                published = h.published.astimezone(timezone.utc).replace(tzinfo=None)
                cur = seen.get(aid)
                if cur is not None and cur["published_utc"] <= published:
                    continue  # keep the earliest instance within this chunk too
                tone, conf = lex.score(h.title)
                seen[aid] = {
                    "article_id": aid,
                    "outlet": outlet,
                    "feed_url": feed,
                    "published_utc": published,
                    "date": published.date(),
                    "title": h.title,
                    "link": h.link,
                    "first_snapshot_ts": snap.timestamp,
                    "tickers": json.dumps(sorted(matcher.match(h.title))),
                    "tone_lexicon": tone,
                    "conf_lexicon": conf,
                    "chunk_id": chunk["chunk_id"],
                }

    # One transaction: articles + the checkpoint flip land together or not at all.
    con.execute("BEGIN")
    try:
        new = store.upsert_articles(con, seen.values())
        store.mark_chunk(con, chunk["chunk_id"], "scraped",
                         snapshots_seen=snapshots_seen,
                         snapshots_parsed=snapshots_parsed, articles_new=new)
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    return {"snapshots_seen": snapshots_seen, "snapshots_parsed": snapshots_parsed,
            "articles_new": new}


def run_scrape(con, cfg: dict[str, Any], *, time_budget_s: float,
               max_chunks: int | None = None, min_interval: float = 1.5,
               cache_dir: str | Path = "var/news_cache",
               ticker_map: str | None = None, retry_failed: bool = False,
               outlets_filter: str | None = None,
               progress: bool = True) -> dict[str, Any]:
    """Work pending chunks until the time budget (or chunk cap) is hit.

    ``outlets_filter`` (core|all|comma list) restricts THIS run to a subset of
    the planned chunks — e.g. to backfill one outlet family first — without
    touching the plan itself.
    """
    wb = Wayback(cache_dir, min_interval_s=min_interval, max_retries=6)
    matcher = TickerMatcher(load_ticker_map(ticker_map) if ticker_map else None)
    lex = LexiconToneScorer()
    outlets = cfg["outlets"]
    priority = {name: spec.get("priority", 1) for name, spec in outlets.items()}

    todo = store.pending_chunks(con, include_failed=retry_failed)
    if outlets_filter and outlets_filter.strip().lower() != "all":
        wanted = set(select_outlets(cfg, outlets_filter))
        todo = [c for c in todo if c["outlet"] in wanted]
    todo.sort(key=lambda c: (priority.get(c["outlet"], 9), c["month"], c["outlet"]))

    t0 = time.monotonic()
    stats = {"chunks_done": 0, "chunks_failed": 0, "articles_new": 0,
             "throttled": False, "last_error": None}
    failure_streak = 0
    for chunk in todo:
        if time.monotonic() - t0 >= time_budget_s:
            break
        if max_chunks is not None and stats["chunks_done"] >= max_chunks:
            break
        spec = outlets.get(chunk["outlet"])
        if spec is None:  # outlet removed from the registry after planning
            store.mark_chunk(con, chunk["chunk_id"], "skipped",
                             error="outlet no longer in outlets.json")
            continue
        try:
            r = scrape_chunk(chunk, spec, wb, matcher, lex, con)
        except (requests.RequestException, OSError) as exc:
            stats["chunks_failed"] += 1
            stats["last_error"] = f"{chunk['chunk_id']}: {exc}"
            store.mark_chunk(con, chunk["chunk_id"], "failed", error=str(exc)[:500])
            failure_streak += 1
            if failure_streak >= FAILURE_STREAK_LIMIT:
                stats["throttled"] = True
                print(f"[scrape] circuit breaker: {failure_streak} consecutive chunk "
                      "failures — stopping politely", file=sys.stderr)
                break
            continue
        failure_streak = 0
        stats["chunks_done"] += 1
        stats["articles_new"] += r["articles_new"]
        if progress:
            print(f"[scrape] {chunk['chunk_id']}: {r['snapshots_seen']} snaps, "
                  f"+{r['articles_new']} articles "
                  f"({stats['chunks_done']} chunks this run)", file=sys.stderr)
    stats["elapsed_s"] = round(time.monotonic() - t0, 1)
    return stats


# --------------------------------------------------------------------------- #
# score (FinBERT, resumable, no network)
# --------------------------------------------------------------------------- #

def run_score(con, *, time_budget_s: float, batch_size: int = 64,
              commit_every: int = 512, progress: bool = True) -> dict[str, Any]:
    """Batch-FinBERT unscored articles; commits every ``commit_every`` rows."""
    scorer = FinbertToneScorer()
    stats = {"scored": 0, "remaining": store.unscored_count(con), "last_error": None}
    if stats["remaining"] == 0:
        return stats
    if not scorer.batch_available:
        # Never stamp degraded zeros as real scores — leave rows unscored.
        stats["last_error"] = "finbert unavailable (transformers/torch not importable)"
        print(f"[score] {stats['last_error']}", file=sys.stderr)
        return stats

    t0 = time.monotonic()
    while time.monotonic() - t0 < time_budget_s:
        batch = store.fetch_unscored(con, commit_every)
        if not batch:
            break
        ids, titles = [b[0] for b in batch], [b[1] for b in batch]
        scores = scorer.score_batch(titles, batch_size=batch_size)
        store.apply_finbert_scores(
            con, [(aid, tone, conf, FINBERT_MODEL_TAG)
                  for aid, (tone, conf) in zip(ids, scores)])
        stats["scored"] += len(batch)
        if progress:
            print(f"[score] {stats['scored']} scored, "
                  f"{store.unscored_count(con)} remaining", file=sys.stderr)
    stats["remaining"] = store.unscored_count(con)
    stats["elapsed_s"] = round(time.monotonic() - t0, 1)
    return stats


# --------------------------------------------------------------------------- #
# retag (re-run ticker matching; map upgrades never require a re-scrape)
# --------------------------------------------------------------------------- #

def run_retag(con, *, ticker_map: str | None = None, batch: int = 5000,
              progress: bool = True) -> dict[str, Any]:
    """Re-match tickers across the whole article store with the given map.

    The scrape stamps tickers with whatever map was active at scrape time, so a
    bigger map would otherwise only apply to future chunks. This walks every
    stored title and rewrites the ``tickers`` column where the match set changed
    — same philosophy as the score stage: upgrade the interpretation, keep the
    scrape. Follow with ``export`` to rebuild the per-ticker CSVs.
    """
    matcher = TickerMatcher(load_ticker_map(ticker_map) if ticker_map else None)
    stats: dict[str, Any] = {"examined": 0, "changed": 0}
    offset = 0
    while True:
        page = store.fetch_for_retag(con, offset, batch)
        if not page:
            break
        changed = []
        for aid, title, old in page:
            new = json.dumps(sorted(matcher.match(title)))
            if new != (old or "[]"):
                changed.append((aid, new))
        store.apply_tickers(con, changed)
        stats["examined"] += len(page)
        stats["changed"] += len(changed)
        offset += batch
        if progress:
            print(f"[retag] {stats['examined']} examined, "
                  f"{stats['changed']} changed", file=sys.stderr)
    return stats


# --------------------------------------------------------------------------- #
# export (atomic CSVs + coverage.json)
# --------------------------------------------------------------------------- #

_TONE_SQL = {
    "finbert-else-lexicon": ("COALESCE(tone_finbert, tone_lexicon)",
                             "COALESCE(conf_finbert, conf_lexicon)", ""),
    "finbert-strict": ("tone_finbert", "conf_finbert",
                       "AND tone_finbert IS NOT NULL"),
    "lexicon": ("tone_lexicon", "conf_lexicon", ""),
}

_MARKET_COLS = ["date", "news_tone", "confidence", "n_articles", "news_volume"]
_TICKER_COLS = ["date", "ticker", "news_tone", "confidence", "n_articles", "news_volume"]


def run_export(con, *, out_dir: str | Path = EXPORT_DIR,
               tone_policy: str = "finbert-else-lexicon") -> dict[str, str]:
    """Aggregate the article store to daily series CSVs; every write atomic."""
    if tone_policy not in _TONE_SQL:
        raise ValueError(f"unknown tone policy {tone_policy!r} (use {sorted(_TONE_SQL)})")
    tone_expr, conf_expr, extra = _TONE_SQL[tone_policy]
    out_dir = Path(out_dir)
    df = con.execute(
        f"SELECT date, {tone_expr} AS tone, {conf_expr} AS conf, tickers "
        f"FROM articles WHERE date IS NOT NULL {extra}").df()

    market_path = out_dir / "news_market_daily.csv"
    ticker_path = out_dir / "news_by_ticker_daily.csv"
    coverage_path = out_dir / "coverage.json"

    if df.empty:
        market = pd.DataFrame(columns=_MARKET_COLS)
        per_ticker = pd.DataFrame(columns=_TICKER_COLS)
    else:
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["conf"] = df["conf"].fillna(0.0)
        market = aggregate_daily(df)
        df["tickers"] = df["tickers"].map(
            lambda t: json.loads(t) if isinstance(t, str) and t else [])
        exploded = df.explode("tickers").dropna(subset=["tickers"])
        exploded = exploded[exploded["tickers"] != ""]
        if exploded.empty:
            per_ticker = pd.DataFrame(columns=_TICKER_COLS)
        else:
            per_ticker = aggregate_daily(exploded, group_extra=["tickers"]).rename(
                columns={"tickers": "ticker"})[_TICKER_COLS]

    store.atomic_write(market_path, market.to_csv(index=False))
    store.atomic_write(ticker_path, per_ticker.to_csv(index=False))

    coverage = store.coverage_summary(con)
    coverage["days_covered"] = int(market["date"].nunique()) if not market.empty else 0
    coverage["gaps"] = _gap_list(market["date"].tolist() if not market.empty else [])
    coverage["tone_policy"] = tone_policy
    store.atomic_write(coverage_path, json.dumps(coverage, indent=2))

    return {"market_csv": str(market_path), "per_ticker_csv": str(ticker_path),
            "coverage_json": str(coverage_path)}


def _gap_list(dates: list[str], top: int = 10) -> list[dict[str, Any]]:
    """Longest runs of calendar days with zero articles inside the covered span."""
    if len(dates) < 2:
        return []
    have = set(dates)
    full = pd.date_range(dates[0], dates[-1], freq="D").strftime("%Y-%m-%d")
    gaps, run_start, prev_missing = [], None, False
    for d in full:
        missing = d not in have
        if missing and not prev_missing:
            run_start = d
        if not missing and prev_missing:
            gaps.append({"start": run_start, "end": prev_day, "days": _span(run_start, prev_day)})
        prev_missing, prev_day = missing, d
    if prev_missing:
        gaps.append({"start": run_start, "end": prev_day, "days": _span(run_start, prev_day)})
    gaps.sort(key=lambda g: g["days"], reverse=True)
    return gaps[:top]


def _span(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days + 1


# --------------------------------------------------------------------------- #
# manifest (the OMLi progress contract)
# --------------------------------------------------------------------------- #

def write_manifest(con, *, campaign_dir: str | Path = CAMPAIGN_DIR,
                   elapsed_s: float = 0.0, throttled: bool = False,
                   last_error: str | None = None,
                   exports: dict[str, str] | None = None) -> Path:
    counts = store.chunk_counts(con)
    coverage = store.coverage_summary(con)
    unscored = store.unscored_count(con)
    exports = exports or {}
    done = (counts["pending"] == 0 and counts["failed"] == 0
            and unscored == 0 and counts["total"] > 0 and bool(exports))
    manifest = {
        "campaign": "news5y",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(elapsed_s, 1),
        "chunks": counts,
        "articles_total": coverage["articles_total"],
        "articles_unscored_finbert": unscored,
        "date_span": coverage["date_span"],
        "per_ticker_coverage_days": coverage["per_ticker_coverage_days"],
        "per_outlet_articles": coverage["per_outlet_articles"],
        "exports": exports,
        "throttled": throttled,
        "last_error": last_error,
        "done": done,
    }
    path = Path(campaign_dir) / "manifest.json"
    store.atomic_write(path, json.dumps(manifest, indent=2))
    return path.resolve()


def _log_run(verb: str, stats: dict[str, Any],
             campaign_dir: str | Path = CAMPAIGN_DIR) -> None:
    line = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "verb": verb, **stats}
    path = Path(campaign_dir) / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, default=str) + "\n")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _add_common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--db", default=str(Path(CAMPAIGN_DIR) / "news_articles.duckdb"))
    ap.add_argument("--outlets-config", default=str(DEFAULT_OUTLETS_JSON))
    ap.add_argument("--campaign-dir", default=str(CAMPAIGN_DIR))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Chunked, resumable Wayback news campaign (see module docstring)")
    sub = ap.add_subparsers(dest="verb", required=True)

    p = sub.add_parser("plan", help="seed (outlet x month) chunks")
    _add_common(p)
    p.add_argument("--outlets", default="core", help="core | all | comma list")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--probe", action="store_true",
                   help="also CDX-probe snapshot density per outlet-year")
    p.add_argument("--probe-only", action="store_true",
                   help="probe WITHOUT seeding chunks (promotion evidence for "
                        "priority-2/3 outlets)")
    p.add_argument("--cache-dir", default="var/news_cache")
    p.add_argument("--min-interval", type=float, default=1.5)

    p = sub.add_parser("scrape", help="work pending chunks within a time budget")
    _add_common(p)
    p.add_argument("--time-budget-s", type=float, default=3000)
    p.add_argument("--max-chunks", type=int, default=None)
    p.add_argument("--min-interval", type=float, default=1.5)
    p.add_argument("--cache-dir", default="var/news_cache")
    p.add_argument("--ticker-map", default=None)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--outlets", default=None,
                   help="restrict this run to a subset of planned chunks "
                        "(core | all | comma list); the plan is untouched")

    p = sub.add_parser("retag", help="re-run ticker matching over the whole store")
    _add_common(p)
    p.add_argument("--ticker-map", default=None,
                   help="ticker,name CSV (default: news/ticker_map.csv if present)")
    p.add_argument("--batch", type=int, default=5000)

    p = sub.add_parser("score", help="batch-FinBERT unscored articles")
    _add_common(p)
    p.add_argument("--time-budget-s", type=float, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--commit-every", type=int, default=512)

    p = sub.add_parser("export", help="write daily series CSVs + coverage.json")
    _add_common(p)
    p.add_argument("--out-dir", default=str(EXPORT_DIR))
    p.add_argument("--tone-policy", default="finbert-else-lexicon",
                   choices=sorted(_TONE_SQL))

    p = sub.add_parser("status", help="refresh + print the manifest")
    _add_common(p)
    p.add_argument("--json", action="store_true", help="print manifest JSON to stdout")

    p = sub.add_parser("run", help="plan-if-needed -> scrape -> score -> export")
    _add_common(p)
    p.add_argument("--outlets", default="core")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--time-budget-s", type=float, default=3000)
    p.add_argument("--max-chunks", type=int, default=None)
    p.add_argument("--min-interval", type=float, default=1.5)
    p.add_argument("--cache-dir", default="var/news_cache")
    p.add_argument("--ticker-map", default=None)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--commit-every", type=int, default=512)
    p.add_argument("--out-dir", default=str(EXPORT_DIR))
    p.add_argument("--tone-policy", default="finbert-else-lexicon",
                   choices=sorted(_TONE_SQL))

    a = ap.parse_args(argv)
    con = store.open_db(a.db)
    stats: dict[str, Any] = {}
    throttled, last_error, exports, rc = False, None, _existing_exports(a), 0
    t0 = time.monotonic()

    try:
        if a.verb == "plan":
            cfg = load_outlets(a.outlets_config)
            if a.probe_only:
                stats = {"chunks_seeded": 0}
            else:
                n = plan_chunks(cfg, con, selector=a.outlets, start=a.start, end=a.end)
                stats = {"chunks_seeded": n}
                print(f"[plan] seeded {n} new chunks "
                      f"({store.chunk_counts(con)['total']} total)", file=sys.stderr)
            if a.probe or a.probe_only:
                stats["probe"] = probe_outlets(
                    cfg, selector=a.outlets, cache_dir=a.cache_dir,
                    min_interval=a.min_interval)

        elif a.verb == "scrape":
            cfg = load_outlets(a.outlets_config)
            stats = run_scrape(con, cfg, time_budget_s=a.time_budget_s,
                               max_chunks=a.max_chunks, min_interval=a.min_interval,
                               cache_dir=a.cache_dir,
                               ticker_map=_resolve_ticker_map(a.ticker_map),
                               retry_failed=a.retry_failed,
                               outlets_filter=a.outlets)
            throttled, last_error = stats["throttled"], stats["last_error"]

        elif a.verb == "retag":
            stats = run_retag(con, ticker_map=_resolve_ticker_map(a.ticker_map),
                              batch=a.batch)

        elif a.verb == "score":
            stats = run_score(con, time_budget_s=a.time_budget_s,
                              batch_size=a.batch_size, commit_every=a.commit_every)
            last_error = stats["last_error"]

        elif a.verb == "export":
            exports = run_export(con, out_dir=a.out_dir, tone_policy=a.tone_policy)
            stats = {"exports": exports}

        elif a.verb == "status":
            stats = {}

        elif a.verb == "run":
            cfg = load_outlets(a.outlets_config)
            # Always (re-)plan: seed_chunks is idempotent and additive, so new
            # outlets/months in the registry flow in without a manual step.
            seeded = plan_chunks(cfg, con, selector=a.outlets,
                                 start=a.start, end=a.end)
            if seeded:
                print(f"[plan] seeded {seeded} new chunks", file=sys.stderr)
            stats["chunks_seeded"] = seeded
            budget = a.time_budget_s
            # 60/40 scrape/score split so small (probe) budgets still score some
            # of the backlog; export headroom is carved from the score share.
            scrape_stats = run_scrape(
                con, cfg, time_budget_s=budget * 0.6, max_chunks=a.max_chunks,
                min_interval=a.min_interval, cache_dir=a.cache_dir,
                ticker_map=_resolve_ticker_map(a.ticker_map),
                retry_failed=a.retry_failed)
            throttled, last_error = scrape_stats["throttled"], scrape_stats["last_error"]
            remaining = budget - (time.monotonic() - t0) - 30  # export headroom
            score_stats = {}
            if remaining > 20:
                score_stats = run_score(con, time_budget_s=remaining,
                                        batch_size=a.batch_size,
                                        commit_every=a.commit_every)
                last_error = score_stats.get("last_error") or last_error
            exports = run_export(con, out_dir=a.out_dir, tone_policy=a.tone_policy)
            stats.update({"scrape": scrape_stats, "score": score_stats,
                          "exports": exports})
    except Exception as exc:  # still write an honest manifest, then fail loudly
        last_error = f"{type(exc).__name__}: {exc}"
        rc = 1
        print(f"[{a.verb}] ERROR {last_error}", file=sys.stderr)

    elapsed = time.monotonic() - t0
    _log_run(a.verb, {"elapsed_s": round(elapsed, 1), "throttled": throttled,
                      "last_error": last_error, **_flat_summary(stats)},
             campaign_dir=a.campaign_dir)
    manifest_path = write_manifest(con, campaign_dir=a.campaign_dir,
                                   elapsed_s=elapsed, throttled=throttled,
                                   last_error=last_error, exports=exports)
    con.close()
    if a.verb == "status" and a.json:
        print(manifest_path.read_text(encoding="utf-8"))
    print(manifest_path)  # the readback contract: final stdout line = manifest path
    return rc


def _existing_exports(a: argparse.Namespace) -> dict[str, str]:
    """Exports from a prior invocation still count toward manifest 'done'."""
    out_dir = Path(getattr(a, "out_dir", EXPORT_DIR))
    paths = {"market_csv": out_dir / "news_market_daily.csv",
             "per_ticker_csv": out_dir / "news_by_ticker_daily.csv",
             "coverage_json": out_dir / "coverage.json"}
    return {k: str(p) for k, p in paths.items() if p.exists()}


def _flat_summary(stats: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for k, v in stats.items():
        if isinstance(v, dict):
            flat.update({f"{k}_{k2}": v2 for k2, v2 in v.items()
                         if not isinstance(v2, dict)})
        else:
            flat[k] = v
    return flat


if __name__ == "__main__":
    raise SystemExit(main())
