"""Per-ticker leak-safe study: does a ticker's own news tone predict its own returns?

The market-level study (`news_return_study.py`) asked whether aggregate news tone
predicts SPY. This asks the finer question: pool every adequately-covered ticker and
test whether **ticker-level** news tone predicts **that ticker's** forward return.

    per-ticker news series (date,ticker,news_tone,...)
        for each ticker with >= --min-headlines coverage:
            fetch its own daily closes -> forward returns
            map news dates -> that ticker's next trading day (no lookahead)
            engineer trailing tone features
            merge -> one ticker panel
        pool all tickers -> one table, TEMPORAL split by date (leak-safe)
        -> mira run --split-strategy temporal

    python scripts/news_ticker_study.py \
        --news data/sample/news_wayback_wide_by_ticker.csv \
        --horizon 5 --min-headlines 40 --out data/sample/news_ticker_study.csv --run-mira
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

from news.market import fetch_daily_close, forward_returns, map_to_next_trading_day  # noqa: E402


def _ticker_panel(tk: str, news_tk: pd.DataFrame, start: str, end: str,
                  horizons: tuple[int, ...]) -> pd.DataFrame | None:
    """Build one ticker's (date, features, fwd_ret) panel, or None if no price data."""
    try:
        closes = fetch_daily_close(tk, start, end)
    except Exception:
        return None
    if closes.empty or len(closes) < 60:
        return None
    rets = forward_returns(closes, horizons)
    trading_days = closes["date"].tolist()

    mapping = map_to_next_trading_day(news_tk["date"].tolist(), trading_days)
    nt = news_tk[news_tk["date"].isin(mapping)].copy()
    if nt.empty:
        return None
    nt["td"] = nt["date"].map(mapping)
    nt["_w"] = nt["confidence"].clip(lower=1e-6) * nt["n_articles"].clip(lower=1)
    nt["_wt"] = nt["news_tone"] * nt["_w"]
    g = nt.groupby("td")
    agg = g.agg(_wt=("_wt", "sum"), _w=("_w", "sum"),
                news_confidence=("confidence", "mean"),
                news_volume=("n_articles", "sum")).reset_index().rename(columns={"td": "date"})
    agg["news_tone"] = agg["_wt"] / agg["_w"].where(agg["_w"] > 0)
    agg = agg.drop(columns=["_wt", "_w"]).sort_values("date").reset_index(drop=True)

    # Trailing, causal features (per ticker).
    agg["tone_ma5"] = agg["news_tone"].rolling(5, min_periods=2).mean()
    agg["tone_chg"] = agg["news_tone"].diff()
    roll = agg["news_tone"].rolling(10, min_periods=3)
    agg["tone_z10"] = (agg["news_tone"] - roll.mean()) / roll.std(ddof=0)
    agg["log_volume"] = np.log1p(agg["news_volume"])

    panel = rets.merge(agg, on="date", how="inner")
    panel["ticker"] = tk
    return panel


def build_panel(news_csv: str, horizons: tuple[int, ...], min_headlines: int,
                pace_s: float = 0.4) -> tuple[pd.DataFrame, dict]:
    news = pd.read_csv(news_csv).dropna(subset=["date", "ticker"])
    start = news["date"].min()
    end = (pd.Timestamp(news["date"].max()) + pd.Timedelta(days=10)).date().isoformat()

    counts = news.groupby("ticker").size().sort_values(ascending=False)
    kept = counts[counts >= min_headlines].index.tolist()
    stats = {"tickers_total": int(counts.size), "tickers_kept": len(kept),
             "min_headlines": min_headlines, "panels": 0, "skipped_no_price": []}

    frames = []
    for tk in kept:
        panel = _ticker_panel(tk, news[news["ticker"] == tk], start, end, horizons)
        if panel is None or panel.empty:
            stats["skipped_no_price"].append(tk)
            continue
        frames.append(panel)
        stats["panels"] += 1
        print(f"  {tk:6s} {len(panel):4d} ticker-days ({int(counts[tk])} headlines)",
              file=sys.stderr)
        time.sleep(pace_s)   # polite to Yahoo
    if not frames:
        return pd.DataFrame(), stats
    return pd.concat(frames, ignore_index=True), stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-ticker news-tone -> own forward return (leak-safe panel)")
    ap.add_argument("--news", default="data/sample/news_wayback_wide_by_ticker.csv")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--min-headlines", type=int, default=40,
                    help="drop tickers with fewer total headlines than this")
    ap.add_argument("--out", default="data/sample/news_ticker_study.csv")
    ap.add_argument("--run-mira", action="store_true")
    a = ap.parse_args(argv)

    horizons = tuple(sorted({1, 5, a.horizon}))
    panel, stats = build_panel(a.news, horizons, a.min_headlines)
    target = f"fwd_ret_{a.horizon}d"
    feats = ["news_tone", "news_confidence", "news_volume",
             "tone_ma5", "tone_chg", "tone_z10", "log_volume"]

    if panel.empty:
        print(f"[panel] EMPTY — no ticker cleared --min-headlines={a.min_headlines}. stats={stats}")
        return 1

    model = panel.dropna(subset=[target] + feats).sort_values("date").reset_index(drop=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # keep 'ticker' for reference/inspection; mira modeling uses date+feats+target
    model[["date", "ticker", target] + feats].to_csv(out, index=False)

    print(f"[panel] tickers={stats['panels']}/{stats['tickers_kept']} kept "
          f"(of {stats['tickers_total']}) | pooled rows={len(model)} "
          f"| span={model['date'].iloc[0]}..{model['date'].iloc[-1]}")
    corr = model[feats + [target]].corr()[target].drop(target)
    print("[panel] |corr| of each feature with target (pooled):")
    for k, v in corr.reindex(corr.abs().sort_values(ascending=False).index).items():
        print(f"         {k:16s} {v:+.4f}")
    print(f"wrote {out}")

    if a.run_mira:
        # drop the reference ticker column so mira models on numeric features only
        model_csv = out.with_name(out.stem + "_model.csv")
        model[["date", target] + feats].to_csv(model_csv, index=False)
        cmd = [sys.executable, "mira_cli.py", "run", "--data", str(model_csv),
               "--target", target, "--task", "regression",
               "--split-strategy", "temporal", "--time-column", "date"]
        print("\n[panel] invoking:", " ".join(cmd))
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
