"""Market index daily closes + forward returns — the target side of a news study.

Keyless Yahoo v8 chart API (Stooq now bot-walls). Used to test whether a daily
news-sentiment series has any leak-safe predictive relationship to forward market
returns. Kept tiny and dependency-light; the fetch is injectable for offline tests.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

import pandas as pd
import requests

_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
_UA = {"User-Agent": "Mozilla/5.0 (mira-news-research; personal research)"}


def _epoch(d: str) -> int:
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp())


def fetch_daily_close(
    symbol: str,
    start: str,
    end: str,
    *,
    timeout_s: float = 30.0,
) -> pd.DataFrame:
    """Return a ``[date, close]`` frame of daily closes for ``symbol`` (trading days only)."""
    url = _CHART.format(sym=symbol)
    params = {"period1": str(_epoch(start)), "period2": str(_epoch(end)), "interval": "1d"}
    r = requests.get(url, params=params, timeout=timeout_s, headers=_UA)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts = res["timestamp"]
    close = res["indicators"]["quote"][0]["close"]
    rows = [
        {"date": datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat(), "close": c}
        for t, c in zip(ts, close)
        if c is not None
    ]
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def forward_returns(
    closes: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5),
) -> pd.DataFrame:
    """Add ``fwd_ret_{h}d`` columns = close[t+h]/close[t] - 1 (leak-safe: strictly future)."""
    out = closes.sort_values("date").reset_index(drop=True).copy()
    for h in horizons:
        out[f"fwd_ret_{h}d"] = out["close"].shift(-h) / out["close"] - 1.0
    return out


def map_to_next_trading_day(news_dates: list[str], trading_days: list[str]) -> dict[str, str]:
    """Map each news calendar date to the next trading day >= it (weekend news -> Monday).

    Ensures a signal built from day-*t* news is only ever paired with a return that
    starts on or after the first tradeable day — no lookahead.
    """
    td = sorted(trading_days)
    ser = pd.Series(td)
    out: dict[str, str] = {}
    for d in news_dates:
        idx = ser.searchsorted(d, side="left")
        if idx < len(td):
            out[d] = td[idx]
    return out


_FetchFn = Callable[[str, str, str], pd.DataFrame]
