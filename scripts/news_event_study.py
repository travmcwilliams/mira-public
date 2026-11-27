"""All-sentiment news event study: ticker-day news events -> forward & excess returns.

Expands the ad-hoc negative-only event file (negative_event_study_events.csv, 68 rows)
to the full corpus: every adequately-covered ticker-day with news, across ALL sentiment,
bucketed negative / neutral / positive. For each event we compute the ticker's own
forward returns and SPY-excess returns at several horizons.

Honesty rules the old ad-hoc build violated:
  * An event only maps to a trading day if one exists within --max-gap-days of the
    event date. This drops pre-IPO / delisted / long-gap events instead of silently
    pairing them with the first available price (the HOOD-March-2021 bug).
  * News days that map to the same trading day (Sat+Sun -> Monday) are merged into
    ONE event (confidence*volume-weighted tone), so no return is counted twice.
  * The built-in analysis reports MEDIANS with a BLOCK bootstrap resampling whole
    trading days, so a meme-squeeze row can't manufacture a signal and same-day
    cross-ticker clustering doesn't shrink the CIs.

Remaining caveat printed with results: overlapping multi-day horizons still induce
serial dependence; the day-block CIs are honest at 1d, optimistic at 21d.

    python scripts/news_event_study.py \
        --news data/news_campaign/news_by_ticker_daily.csv \
        --out data/news_campaign/all_sentiment_event_study.csv
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_ACQUIRE = Path(__file__).resolve().parents[1] / "acquire"
if str(_ACQUIRE) not in sys.path:
    sys.path.insert(0, str(_ACQUIRE))

from news.market import fetch_daily_close, forward_returns  # noqa: E402

HORIZONS = (1, 5, 10, 21)


def bucket_tone(tone: float, neg: float, pos: float) -> str:
    if tone <= neg:
        return "negative"
    if tone >= pos:
        return "positive"
    return "neutral"


def map_events_to_trading_days(
    event_dates: pd.Series, trading_days: list[str], max_gap_days: int
) -> pd.Series:
    """Map each event date to the next trading day, or NaN if none within max_gap_days.

    The gap cap is the pre-IPO fix: without it, an event before a ticker's first
    trading day maps to its IPO day and inherits a phantom return.
    """
    td = pd.Series(sorted(trading_days))
    idx = td.searchsorted(event_dates, side="left")
    mapped = pd.Series(
        [td.iloc[i] if i < len(td) else None for i in idx], index=event_dates.index
    )
    gap = (pd.to_datetime(mapped) - pd.to_datetime(event_dates)).dt.days
    return mapped.where(gap.notna() & (gap <= max_gap_days))


def _ticker_events(
    tk: str,
    news_tk: pd.DataFrame,
    start: str,
    end: str,
    spy_rets: pd.DataFrame,
    max_gap_days: int,
) -> pd.DataFrame | None:
    """One ticker's events with fwd + SPY-excess returns, or None if no usable prices."""
    try:
        closes = fetch_daily_close(tk, start, end)
    except Exception:
        return None
    if closes.empty or len(closes) < 60:
        return None
    rets = forward_returns(closes, HORIZONS)

    ev = news_tk.copy()
    ev["td"] = map_events_to_trading_days(ev["date"], closes["date"].tolist(), max_gap_days)
    ev = ev.dropna(subset=["td"])
    if ev.empty:
        return None

    # Merge news days sharing a trading day (weekend -> Monday) into one event so a
    # single return is never counted twice; tone is confidence*volume-weighted.
    ev["_w"] = ev["confidence"].clip(lower=1e-6) * ev["n_articles"].clip(lower=1)
    ev["_wt"] = ev["news_tone"] * ev["_w"]
    g = ev.groupby("td")
    ev = g.agg(date=("date", "min"), _wt=("_wt", "sum"), _w=("_w", "sum"),
               confidence=("confidence", "mean"),
               n_articles=("n_articles", "sum")).reset_index()
    ev["news_tone"] = ev["_wt"] / ev["_w"].where(ev["_w"] > 0)
    ev = ev.drop(columns=["_wt", "_w"]).dropna(subset=["news_tone"])
    ev["ticker"] = tk

    ret_cols = [f"fwd_ret_{h}d" for h in HORIZONS]
    ev = ev.merge(rets[["date"] + ret_cols], left_on="td", right_on="date",
                  suffixes=("", "_td")).drop(columns=["date_td"])
    spy = spy_rets.rename(columns={c: c.replace("fwd_ret", "spy_ret") for c in ret_cols})
    ev = ev.merge(spy[["date"] + [c.replace("fwd_ret", "spy_ret") for c in ret_cols]],
                  left_on="td", right_on="date", suffixes=("", "_spy"), how="left")
    ev = ev.drop(columns=[c for c in ("date_spy",) if c in ev.columns])
    for h in HORIZONS:
        ev[f"xs_ret_{h}d"] = ev[f"fwd_ret_{h}d"] - ev[f"spy_ret_{h}d"]
    return ev


def build_events(
    news_csv: str,
    min_articles: int,
    min_events: int,
    neg_threshold: float,
    pos_threshold: float,
    max_gap_days: int,
    pace_s: float = 0.4,
) -> tuple[pd.DataFrame, dict]:
    news = pd.read_csv(news_csv).dropna(subset=["date", "ticker", "news_tone"])
    news = news[news["n_articles"] >= min_articles].copy()

    start = news["date"].min()
    end = (pd.Timestamp(news["date"].max()) + pd.Timedelta(days=45)).date().isoformat()

    counts = news.groupby("ticker").size().sort_values(ascending=False)
    kept = counts[counts >= min_events].index.tolist()
    stats = {"tickers_total": int(counts.size), "tickers_kept": len(kept),
             "events_in": int(len(news)), "panels": 0,
             "skipped_no_price": [], "events_dropped_or_merged": 0}

    spy_rets = forward_returns(fetch_daily_close("SPY", start, end), HORIZONS)

    frames = []
    for tk in kept:
        news_tk = news[news["ticker"] == tk]
        ev = _ticker_events(tk, news_tk, start, end, spy_rets, max_gap_days)
        if ev is None or ev.empty:
            stats["skipped_no_price"].append(tk)
            continue
        stats["events_dropped_or_merged"] += len(news_tk) - len(ev)
        frames.append(ev)
        stats["panels"] += 1
        print(f"  {tk:6s} {len(ev):4d} events", file=sys.stderr)
        time.sleep(pace_s)   # polite to Yahoo
    if not frames:
        return pd.DataFrame(), stats
    events = pd.concat(frames, ignore_index=True)
    events["sentiment"] = events["news_tone"].apply(
        lambda t: bucket_tone(t, neg_threshold, pos_threshold)
    )
    return events, stats


def _block_boot_medians(sub: pd.DataFrame, col: str, rng: np.random.Generator,
                        n_boot: int) -> np.ndarray | None:
    """Bootstrap the median of ``col`` resampling whole trading days (day blocks)."""
    d = sub.dropna(subset=[col])
    if len(d) < 10:
        return None
    by_day = {td: g[col].to_numpy() for td, g in d.groupby("td")}
    days = list(by_day)
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(len(days), size=len(days), replace=True)
        out[i] = np.median(np.concatenate([by_day[days[j]] for j in pick]))
    return out


def print_study(events: pd.DataFrame, n_boot: int = 2000, seed: int = 7) -> None:
    """Per-bucket median xs_ret with a day-block bootstrap — the honest readout."""
    rng = np.random.default_rng(seed)
    print("\n[study] median SPY-excess return by sentiment bucket "
          "(day-block bootstrap 95% CI on the median):")
    print(f"{'bucket':10s} {'horizon':8s} {'n':>5s} {'median':>9s} "
          f"{'ci_lo':>9s} {'ci_hi':>9s} {'mean':>9s}")
    boots: dict[tuple[str, int], np.ndarray] = {}
    for bucket in ("negative", "neutral", "positive"):
        sub = events[events["sentiment"] == bucket]
        for h in HORIZONS:
            col = f"xs_ret_{h}d"
            b = _block_boot_medians(sub, col, rng, n_boot)
            if b is None:
                continue
            boots[(bucket, h)] = b
            x = sub[col].dropna().to_numpy()
            lo, hi = np.percentile(b, [2.5, 97.5])
            sig = " *" if (lo > 0 or hi < 0) else ""
            print(f"{bucket:10s} {h:>2d}d      {len(x):5d} {np.median(x):+9.4f} "
                  f"{lo:+9.4f} {hi:+9.4f} {np.mean(x):+9.4f}{sig}")
    print("\n[study] tone gradient, median(positive) - median(negative):")
    for h in HORIZONS:
        bp, bn = boots.get(("positive", h)), boots.get(("negative", h))
        if bp is None or bn is None:
            continue
        diff = bp - bn
        lo, hi = np.percentile(diff, [2.5, 97.5])
        sig = " *" if (lo > 0 or hi < 0) else ""
        print(f"  {h:>2d}d  {np.median(diff):+9.4f}  CI [{lo:+9.4f}, {hi:+9.4f}]{sig}")
    print("[study] * = CI excludes zero. Day blocks absorb same-day clustering; "
          "overlapping multi-day horizons still make long-horizon CIs optimistic.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="All-sentiment news event study (leak-safe)")
    ap.add_argument("--news", default="data/news_campaign/news_by_ticker_daily.csv")
    ap.add_argument("--min-articles", type=int, default=1,
                    help="minimum articles on the ticker-day to count as an event")
    ap.add_argument("--min-events", type=int, default=3,
                    help="drop tickers with fewer total events than this")
    ap.add_argument("--neg-threshold", type=float, default=-0.15)
    ap.add_argument("--pos-threshold", type=float, default=0.15)
    ap.add_argument("--max-gap-days", type=int, default=5,
                    help="drop events with no trading day within this many calendar days")
    ap.add_argument("--out", default="data/news_campaign/all_sentiment_event_study.csv")
    ap.add_argument("--run-mira", action="store_true")
    a = ap.parse_args(argv)

    events, stats = build_events(a.news, a.min_articles, a.min_events,
                                 a.neg_threshold, a.pos_threshold, a.max_gap_days)
    if events.empty:
        print(f"[events] EMPTY — stats={stats}")
        return 1

    keep = (["date", "td", "ticker", "sentiment", "news_tone", "confidence", "n_articles"]
            + [f"fwd_ret_{h}d" for h in HORIZONS]
            + [f"xs_ret_{h}d" for h in HORIZONS])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    events = events.sort_values(["date", "ticker"]).reset_index(drop=True)
    events[keep].to_csv(out, index=False)

    print(f"[events] tickers={stats['panels']}/{stats['tickers_kept']} kept "
          f"(of {stats['tickers_total']}) | events={len(events)} "
          f"({stats['events_dropped_or_merged']} gap-dropped or same-trading-day-merged, "
          f"max gap {a.max_gap_days}d) | span={events['date'].iloc[0]}..{events['date'].iloc[-1]}")
    print(f"[events] sentiment mix: {events['sentiment'].value_counts().to_dict()}")
    if stats["skipped_no_price"]:
        print(f"[events] skipped (no price data): {', '.join(stats['skipped_no_price'])}")
    print_study(events)
    print(f"wrote {out}")

    if a.run_mira:
        # numeric-only variant: predict 5d excess return from tone/coverage features
        model_csv = out.with_name(out.stem + "_model.csv")
        feats = ["news_tone", "confidence", "n_articles"]
        target = "xs_ret_5d"
        model = events.dropna(subset=[target] + feats)
        model[["date", target] + feats].to_csv(model_csv, index=False)
        cmd = [sys.executable, "mira_cli.py", "run", "--data", str(model_csv),
               "--target", target, "--task", "regression",
               "--split-strategy", "temporal", "--time-column", "date"]
        print("\n[events] invoking:", " ".join(cmd))
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
