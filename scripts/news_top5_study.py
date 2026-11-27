"""Build the CNBC "top-5 headlines per day" study dataset from the campaign store.

For each calendar day, take the 5 highest-salience CNBC-family headlines
(salience = tone-model confidence, FinBERT when scored, else lexicon) and emit:

  * ``cnbc_top5_daily.csv``       — browse file: daily stats + the 5 headline texts
  * ``cnbc_top5_daily_model.csv`` — numeric-only file for the mira pipeline,
    optionally joined to next-trading-day forward index returns (leak-safe:
    weekend/holiday news maps forward to the next session, never back).

    python scripts/news_top5_study.py                         # with SPY join
    python scripts/news_top5_study.py --no-market             # offline
    python scripts/news_top5_study.py --symbol ^GSPC --top 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ACQUIRE = Path(__file__).resolve().parents[1] / "acquire"
if str(_ACQUIRE) not in sys.path:
    sys.path.insert(0, str(_ACQUIRE))

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402

from news.market import fetch_daily_close, forward_returns, map_to_next_trading_day  # noqa: E402
from news.store import atomic_write  # noqa: E402

DB = "var/news_campaign/news_articles.duckdb"
OUT_DIR = Path("data/news_campaign")

_SQL = """
WITH scored AS (
    SELECT date,
           title,
           COALESCE(tone_finbert, tone_lexicon) AS tone,
           COALESCE(conf_finbert, conf_lexicon) AS conf,
           row_number() OVER (
               PARTITION BY date
               ORDER BY COALESCE(conf_finbert, conf_lexicon) DESC,
                        abs(COALESCE(tone_finbert, tone_lexicon)) DESC,
                        article_id
           ) AS rank
    FROM articles
    WHERE outlet LIKE 'cnbc%' AND date IS NOT NULL
),
day_totals AS (
    SELECT date, count(*) AS n_articles_day
    FROM articles WHERE outlet LIKE 'cnbc%' AND date IS NOT NULL
    GROUP BY date
)
SELECT s.date, s.rank, s.title, s.tone, s.conf, d.n_articles_day
FROM scored s JOIN day_totals d USING (date)
WHERE s.rank <= ?
ORDER BY s.date, s.rank
"""


def build_top5(con, top: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (browse_df with headlines, model_df numeric-only), one row per day."""
    raw = con.execute(_SQL, [top]).df()
    if raw.empty:
        raise SystemExit("no CNBC articles in the store yet — scrape first")
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")

    rows = []
    for date, g in raw.groupby("date", sort=True):
        g = g.sort_values("rank")
        tones, confs = g["tone"], g["conf"]
        wsum, csum = float((tones * confs).sum()), float(confs.sum())
        row = {
            "date": date,
            "top5_tone": round(wsum / csum, 6) if csum > 0 else round(tones.mean(), 6),
            "top5_conf": round(float(confs.mean()), 6),
            "tone_dispersion": round(float(tones.std(ddof=0)), 6),
            "pos_share": round(float((tones > 0).mean()), 6),
            "neg_share": round(float((tones < 0).mean()), 6),
            "n_top": int(len(g)),
            "n_articles_day": int(g["n_articles_day"].iloc[0]),
        }
        for i, title in enumerate(g["title"].tolist(), start=1):
            row[f"headline_{i}"] = title
        rows.append(row)
    browse = pd.DataFrame(rows)

    numeric_cols = ["date", "top5_tone", "top5_conf", "tone_dispersion",
                    "pos_share", "neg_share", "n_top", "n_articles_day"]
    return browse, browse[numeric_cols].copy()


def join_market(model: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Attach next-trading-day forward returns (leak-safe) to each news day."""
    start = model["date"].min()
    end = (pd.Timestamp(model["date"].max()) + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    closes = forward_returns(fetch_daily_close(symbol, start, end), horizons=(1, 5))
    next_td = map_to_next_trading_day(model["date"].tolist(), closes["date"].tolist())
    model = model.copy()
    model["mkt_date"] = model["date"].map(next_td)
    merged = model.merge(
        closes[["date", "fwd_ret_1d", "fwd_ret_5d"]].rename(columns={"date": "mkt_date"}),
        on="mkt_date", how="left")
    return merged.dropna(subset=["fwd_ret_1d"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=DB)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--symbol", default="SPY",
                    help="index/ETF for the forward-return join (Yahoo symbol)")
    ap.add_argument("--no-market", action="store_true",
                    help="skip the market join (offline)")
    a = ap.parse_args(argv)

    con = duckdb.connect(a.db, read_only=True)
    browse, model = build_top5(con, a.top)
    con.close()

    if not a.no_market:
        model = join_market(model, a.symbol)

    out_dir = Path(a.out_dir)
    browse_p = out_dir / "cnbc_top5_daily.csv"
    model_p = out_dir / "cnbc_top5_daily_model.csv"
    atomic_write(browse_p, browse.to_csv(index=False))
    atomic_write(model_p, model.to_csv(index=False))
    span = f"{browse['date'].iloc[0]}..{browse['date'].iloc[-1]}"
    print(f"wrote {browse_p}  days={len(browse)}  span={span}")
    print(f"wrote {model_p}  rows={len(model)}"
          + ("" if a.no_market else f"  (joined {a.symbol} fwd returns)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
