"""Leak-safe study: does daily market news-tone predict forward market returns?

Builds a modeling table pairing day-*t* news features with SPY forward returns, then
runs it through mira's pipeline under a **temporal** split (never random — random
splits inflate forward-return R2). The honest expectation is ~0 R2; the point is to
measure it correctly, not to manufacture an edge.

    news series (date,news_tone,...)  +  SPY forward returns
        --map news -> next trading day (no lookahead)
        --engineer tone_ma5/ma20/chg/z, log volume
        --target = fwd_ret_5d
        --> mira run --split-strategy temporal

    python scripts/news_return_study.py --news data/sample/news_wayback_5y.csv \
        --symbol SPY --horizon 5 --out data/sample/news_return_study.csv
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ACQUIRE = Path(__file__).resolve().parents[1] / "acquire"
if str(_ACQUIRE) not in sys.path:
    sys.path.insert(0, str(_ACQUIRE))

from news.market import fetch_daily_close, forward_returns, map_to_next_trading_day  # noqa: E402


def build_table(news_csv: str, symbol: str, horizons: tuple[int, ...]) -> pd.DataFrame:
    news = pd.read_csv(news_csv)
    news = news.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    start, end = news["date"].iloc[0], news["date"].iloc[-1]

    closes = fetch_daily_close(symbol, start, end)
    rets = forward_returns(closes, horizons)
    trading_days = closes["date"].tolist()

    # Map each news date to the next trading day, then aggregate news onto trading days
    # (vectorized, weighted by confidence*volume; no lookahead — weekend news -> Monday).
    mapping = map_to_next_trading_day(news["date"].tolist(), trading_days)
    news = news[news["date"].isin(mapping)].copy()
    news["td"] = news["date"].map(mapping)
    news["_w"] = news["confidence"].clip(lower=1e-6) * news["n_articles"].clip(lower=1)
    news["_wt"] = news["news_tone"] * news["_w"]
    grp = news.groupby("td")
    agg = grp.agg(
        _wt=("_wt", "sum"),
        _w=("_w", "sum"),
        news_confidence=("confidence", "mean"),
        news_volume=("n_articles", "sum"),
    ).reset_index().rename(columns={"td": "date"})
    agg["news_tone"] = agg["_wt"] / agg["_w"].where(agg["_w"] > 0)
    agg = agg.drop(columns=["_wt", "_w"])

    # Engineered, causal (trailing) features — no lookahead.
    agg = agg.sort_values("date").reset_index(drop=True)
    agg["tone_ma5"] = agg["news_tone"].rolling(5, min_periods=2).mean()
    agg["tone_ma20"] = agg["news_tone"].rolling(20, min_periods=5).mean()
    agg["tone_chg"] = agg["news_tone"].diff()
    roll = agg["news_tone"].rolling(20, min_periods=5)
    agg["tone_z20"] = (agg["news_tone"] - roll.mean()) / roll.std(ddof=0)
    agg["log_volume"] = np.log1p(agg["news_volume"])

    table = rets.merge(agg, on="date", how="inner")
    return table


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="News-tone -> forward market return study (leak-safe)")
    ap.add_argument("--news", default="data/sample/news_wayback_5y.csv")
    ap.add_argument("--symbol", default="SPY")
    ap.add_argument("--horizon", type=int, default=5, help="forward-return horizon in days")
    ap.add_argument("--out", default="data/sample/news_return_study.csv")
    ap.add_argument("--run-mira", action="store_true", help="also invoke mira run (temporal)")
    a = ap.parse_args(argv)

    horizons = tuple(sorted({1, 5, a.horizon}))
    table = build_table(a.news, a.symbol, horizons)
    target = f"fwd_ret_{a.horizon}d"
    feats = ["news_tone", "news_confidence", "news_volume", "tone_ma5",
             "tone_ma20", "tone_chg", "tone_z20", "log_volume"]

    # Drop warmup/tail NaNs on the columns that matter for the model.
    model = table.dropna(subset=[target] + feats).reset_index(drop=True)
    keep = ["date", target] + feats
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model[keep].to_csv(out, index=False)

    print(f"[study] rows={len(model)}  span={model['date'].iloc[0]}..{model['date'].iloc[-1]}")
    print(f"[study] target={target}  features={feats}")
    # Quick honest univariate signal check (Pearson) before any model.
    corr = model[feats + [target]].corr()[target].drop(target)
    print("[study] |corr| of each feature with target:")
    for k, v in corr.reindex(corr.abs().sort_values(ascending=False).index).items():
        print(f"         {k:16s} {v:+.4f}")
    print(f"wrote {out}")

    if a.run_mira:
        cmd = [sys.executable, "mira_cli.py", "run", "--data", str(out),
               "--target", target, "--task", "regression",
               "--split-strategy", "temporal", "--time-column", "date"]
        print("\n[study] invoking:", " ".join(cmd))
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
