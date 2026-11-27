"""Orchestrator + CLI: reconstruct a daily news-sentiment series from Wayback.

    for each outlet feed:
        CDX -> daily snapshots in [start, end]
        for each snapshot: raw-fetch -> parse RSS -> headlines
    dedup headlines (by normalized title), date each by its own pubDate,
    score tone, (optionally) match tickers, aggregate to a daily series.

Outputs a canonical market-level CSV (``date,news_tone,confidence,n_articles,
news_volume``) that mira consumes directly:

    python mira_cli.py run --data news_market.csv --target news_tone \
        --task regression --split-strategy temporal --time-column date

Run it:
    python scripts/news_backfill.py --outlets cnbc,nyt_business \
        --start 2021-06-15 --end 2026-06-15 --out data/sample/news_wayback.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import OUTLETS
from .entities import TickerMatcher, load_ticker_map
from .parse import Headline, parse_feed
from .tone import make_tone_scorer
from .wayback import Wayback

_WS = re.compile(r"\s+")


def _norm_title(t: str) -> str:
    return _WS.sub(" ", (t or "").strip().lower())


# Public name — the campaign path (news/campaign.py) shares this dedup key.
norm_title = _norm_title


@dataclass
class BackfillStats:
    outlets: list[str] = field(default_factory=list)
    snapshots_seen: int = 0
    snapshots_parsed: int = 0
    headlines_raw: int = 0
    headlines_unique: int = 0
    dated_in_window: int = 0
    days_covered: int = 0

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


def gather_headlines(
    outlets: list[str],
    start: str,
    end: str,
    wb: Wayback,
    *,
    max_snapshots_per_outlet: int | None = None,
    progress: bool = True,
) -> tuple[list[Headline], BackfillStats]:
    """Enumerate + fetch + parse feeds into a deduped headline list."""
    stats = BackfillStats(outlets=list(outlets))
    seen: dict[str, Headline] = {}
    for outlet in outlets:
        feed_url = OUTLETS.get(outlet, outlet)     # allow a raw URL too
        snaps = wb.cdx_snapshots(feed_url, start, end)
        if max_snapshots_per_outlet:
            snaps = snaps[:max_snapshots_per_outlet]
        if progress:
            print(f"[{outlet}] {len(snaps)} daily snapshots {start}..{end}", file=sys.stderr)
        for i, snap in enumerate(snaps):
            stats.snapshots_seen += 1
            raw = wb.fetch_snapshot_raw(snap)
            if not raw:
                continue
            heads = parse_feed(raw, outlet)
            if heads:
                stats.snapshots_parsed += 1
            for h in heads:
                stats.headlines_raw += 1
                key = f"{outlet}|{_norm_title(h.title)}"
                # Keep the earliest-dated instance of a headline (its true publish).
                cur = seen.get(key)
                if cur is None or (h.published and (cur.published is None or h.published < cur.published)):
                    seen[key] = h
            if progress and (i + 1) % 50 == 0:
                print(f"  {outlet}: {i + 1}/{len(snaps)} snaps, "
                      f"{len(seen)} unique headlines", file=sys.stderr)
    stats.headlines_unique = len(seen)
    return list(seen.values()), stats


def build_series(
    outlets: list[str],
    start: str,
    end: str,
    *,
    cache_dir: str | Path,
    tone: str = "lexicon",
    per_ticker: bool = False,
    ticker_map_csv: str | Path | None = None,
    max_snapshots_per_outlet: int | None = None,
    min_interval_s: float = 1.0,
    progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame | None, BackfillStats]:
    """Full backfill -> (market_daily_df, per_ticker_df_or_None, stats)."""
    wb = Wayback(cache_dir, min_interval_s=min_interval_s)
    scorer = make_tone_scorer(tone)

    headlines, stats = gather_headlines(
        outlets, start, end, wb,
        max_snapshots_per_outlet=max_snapshots_per_outlet, progress=progress)

    start_d, end_d = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    rows = []
    matcher = None
    if per_ticker:
        amap = load_ticker_map(ticker_map_csv) if ticker_map_csv else None
        matcher = TickerMatcher(amap)

    for h in headlines:
        if h.date is None:
            continue
        d = pd.Timestamp(h.date).date()
        if d < start_d or d > end_d:
            continue
        t, c = scorer.score(h.title)
        row = {"date": h.date, "tone": t, "conf": c, "title": h.title, "outlet": h.outlet}
        if matcher is not None:
            row["tickers"] = sorted(matcher.match(h.title))
        rows.append(row)

    stats.dated_in_window = len(rows)
    if not rows:
        return (pd.DataFrame(columns=["date", "news_tone", "confidence",
                                      "n_articles", "news_volume"]), None, stats)

    df = pd.DataFrame(rows)
    market = aggregate_daily(df)
    stats.days_covered = int(market["date"].nunique())

    per_ticker_df = None
    if matcher is not None:
        exploded = df.explode("tickers").dropna(subset=["tickers"])
        exploded = exploded[exploded["tickers"] != ""]
        if not exploded.empty:
            per_ticker_df = aggregate_daily(exploded, group_extra=["tickers"]).rename(
                columns={"tickers": "ticker"})
    return market, per_ticker_df, stats


def aggregate_daily(df: pd.DataFrame, group_extra: list[str] | None = None) -> pd.DataFrame:
    """Confidence-weighted daily tone + article counts (vectorized, pandas-version safe).

    news_tone = sum(tone*conf)/sum(conf)   (falls back to mean tone if all conf 0)
    news_volume = n_articles               (kept as an explicit column too)
    """
    keys = ["date"] + (group_extra or [])
    work = df.copy()
    work["_wt"] = work["tone"] * work["conf"]
    grp = work.groupby(keys, sort=True)
    out = grp.agg(
        _wsum=("_wt", "sum"),
        _csum=("conf", "sum"),
        _tone_mean=("tone", "mean"),
        confidence=("conf", "mean"),
        n_articles=("tone", "size"),
    ).reset_index()

    weighted = out["_wsum"] / out["_csum"].where(out["_csum"] > 0)
    out["news_tone"] = weighted.fillna(out["_tone_mean"]).round(6)
    out["confidence"] = out["confidence"].round(6)
    out["n_articles"] = out["n_articles"].astype(int)
    out["news_volume"] = out["n_articles"]
    cols = keys + ["news_tone", "confidence", "n_articles", "news_volume"]
    return out[cols].sort_values(keys).reset_index(drop=True)


_aggregate = aggregate_daily  # former private name, kept for compatibility


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _resolve_outlets(spec: str) -> list[str]:
    if spec.strip().lower() == "all":
        return list(OUTLETS)
    return [o.strip() for o in spec.split(",") if o.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Reconstruct a daily news-sentiment series from Wayback-archived feeds")
    ap.add_argument("--outlets", default="cnbc,nyt_business",
                    help=f"comma list of {sorted(OUTLETS)} | 'all' | raw feed URLs")
    ap.add_argument("--start", default="2021-06-15")
    ap.add_argument("--end", default="2026-06-15")
    ap.add_argument("--out", default="data/sample/news_wayback.csv",
                    help="market-level daily CSV output")
    ap.add_argument("--cache-dir", default="var/news_cache")
    ap.add_argument("--tone", default="lexicon", choices=["lexicon", "finbert"])
    ap.add_argument("--per-ticker", action="store_true",
                    help="also write a per-ticker series (<out>_by_ticker.csv)")
    ap.add_argument("--ticker-map", default=None,
                    help="CSV of ticker,name to widen entity matching")
    ap.add_argument("--max-snapshots", type=int, default=None,
                    help="cap snapshots per outlet (for a quick bounded run)")
    ap.add_argument("--min-interval", type=float, default=1.0,
                    help="min seconds between archive.org calls (politeness)")
    a = ap.parse_args(argv)

    outlets = _resolve_outlets(a.outlets)
    market, per_ticker, stats = build_series(
        outlets, a.start, a.end,
        cache_dir=a.cache_dir, tone=a.tone, per_ticker=a.per_ticker,
        ticker_map_csv=a.ticker_map, max_snapshots_per_outlet=a.max_snapshots,
        min_interval_s=a.min_interval)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    market.to_csv(out, index=False)
    print(f"\n[stats] {stats.as_dict()}")
    if market.empty:
        print("WARNING: no dated headlines in window — nothing written to the series.",
              file=sys.stderr)
        return 1
    span = (pd.Timestamp(market['date'].iloc[-1]) - pd.Timestamp(market['date'].iloc[0])).days / 365.25
    print(f"wrote {out}  days={len(market)}  "
          f"range={market['date'].iloc[0]}..{market['date'].iloc[-1]}  span={span:.2f}y")
    if per_ticker is not None and not per_ticker.empty:
        pt_out = out.with_name(out.stem + "_by_ticker.csv")
        per_ticker.to_csv(pt_out, index=False)
        print(f"wrote {pt_out}  rows={len(per_ticker)}  "
              f"tickers={per_ticker['ticker'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
