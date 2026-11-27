"""Run a forward-return event study over ANY events table (macro or otherwise).

The generalized entrypoint the news studies specialized: point it at the macro
events store (or any CSV with ``date``/``release_datetime`` + ``event_type``),
give it a price series, and it reports per-event-type forward-return MEDIANS
with circular block-bootstrap confidence intervals against the unconditional
baseline (see ``core/event_study.py`` for the semantics; all date mapping is
the leak-safe ``core/timejoin.py`` logic — weekend roll-forward, gap cap, no
pre-listing phantoms, weekend-merge dedup).

    # from the macro events store, SPY closes fetched live
    python scripts/event_study.py --db var/macro_events/macro_events.duckdb --symbol SPY

    # fully offline: events CSV + closes CSV (columns: date, close)
    python scripts/event_study.py --events data/sample/macro_events.csv \
        --closes data/sample/spy_closes.csv --horizon 1 --horizon 5 \
        --out data/macro_events/event_study.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
_ACQUIRE = _ROOT / "acquire"
for _p in (str(_ROOT), str(_ACQUIRE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.event_study import run_event_study  # noqa: E402
from core.timejoin import DEFAULT_MAX_GAP_DAYS  # noqa: E402


def load_events(a: argparse.Namespace) -> pd.DataFrame:
    """Events from --events CSV or the macro store; normalized to date+event_type."""
    if a.events:
        df = pd.read_csv(a.events)
    else:
        from events.store import fetch_events, open_db

        con = open_db(a.db)
        try:
            df = fetch_events(con, event_type=a.event_type,
                              start=a.start, end=a.end)
        finally:
            con.close()
    if "date" not in df.columns:
        if "release_datetime" not in df.columns:
            raise SystemExit("events need a 'date' or 'release_datetime' column")
        df["date"] = pd.to_datetime(df["release_datetime"]).dt.strftime("%Y-%m-%d")
    if "event_type" not in df.columns:
        df["event_type"] = "event"
    if a.events and a.event_type:
        df = df[df["event_type"] == a.event_type]
    return df.dropna(subset=["date"]).reset_index(drop=True)


def load_closes(a: argparse.Namespace, events: pd.DataFrame,
                max_horizon: int) -> pd.DataFrame:
    """Closes from --closes CSV (offline) or a live Yahoo fetch around the events."""
    if a.closes:
        return pd.read_csv(a.closes)
    from news.market import fetch_daily_close

    pad = pd.Timedelta(days=max_horizon * 2 + 10)
    start = (pd.Timestamp(events["date"].min()) - pad).strftime("%Y-%m-%d")
    end = (pd.Timestamp(events["date"].max()) + pad).strftime("%Y-%m-%d")
    return fetch_daily_close(a.symbol, start, end)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Event study: forward-return medians vs baseline (block bootstrap)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--events", default=None, help="events CSV (offline path)")
    src.add_argument("--db", default="var/macro_events/macro_events.duckdb",
                     help="macro events DuckDB (default source)")
    ap.add_argument("--event-type", default=None, help="filter to one event type")
    ap.add_argument("--start", default=None, help="ISO date filter (store source)")
    ap.add_argument("--end", default=None, help="ISO date filter (store source)")
    ap.add_argument("--closes", default=None,
                    help="closes CSV with date,close columns (offline path)")
    ap.add_argument("--symbol", default="SPY",
                    help="Yahoo symbol to fetch when --closes is absent")
    ap.add_argument("--horizon", type=int, action="append",
                    help="repeatable forward horizon in trading days (default 1,5)")
    ap.add_argument("--max-gap-days", type=int, default=DEFAULT_MAX_GAP_DAYS)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--block-len", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the result table as CSV")
    a = ap.parse_args(argv)

    events = load_events(a)
    if events.empty:
        print("[study] no events matched — nothing to do")
        return 1
    horizons = tuple(a.horizon) if a.horizon else (1, 5)
    closes = load_closes(a, events, max(horizons))

    result = run_event_study(
        events, closes, horizons=horizons,
        max_gap_days=a.max_gap_days, n_boot=a.n_boot,
        block_len=a.block_len, seed=a.seed)
    if result.empty:
        print("[study] no event mapped onto the price series "
              "(check date span / --max-gap-days)")
        return 1

    print(f"[study] events={len(events)}  trading_days={len(closes)}  "
          f"horizons={list(horizons)}  n_boot={a.n_boot} block_len={a.block_len}")
    hdr = (f"{'event_type':<16} {'h':>3} {'n':>5} {'median':>9} "
           f"{'ci_lo':>9} {'ci_hi':>9} {'baseline':>9} {'delta':>9}")
    print(hdr)
    for _, r in result.iterrows():
        print(f"{str(r['event_type']):<16} {int(r['horizon_days']):>3} "
              f"{int(r['n_events']):>5} {r['median_fwd_ret']:>+9.4f} "
              f"{r['ci_lo']:>+9.4f} {r['ci_hi']:>+9.4f} "
              f"{r['baseline_median']:>+9.4f} {r['delta_median']:>+9.4f}")

    if a.out:
        from news.store import atomic_write

        out = Path(a.out)
        atomic_write(out, result.to_csv(index=False))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
