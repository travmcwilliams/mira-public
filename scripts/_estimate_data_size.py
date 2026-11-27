"""Estimate full MIRA stock panel size with all available + planned features."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd

DB = Path(os.environ.get("MIRA_MARKET_DB", "data/market.db"))

# Current MIRA panel (built)
CURRENT_COLS = 17
CURRENT_500_ROWS = 612_617
CURRENT_500_MB = 179
CURRENT_901_ROWS = 1_103_663
CURRENT_901_MB = 322

# stock_feature_snapshots full schema (numeric + flags + text)
SNAPSHOT_NUMERIC_FEATURES = 52  # from schema count
SNAPSHOT_FLAGS = 5  # options_available, fundamentals_available, etc.
SNAPSHOT_META = 6  # ids, dates, universe, json blobs (stored as cols in wide export ~3-5)

# Planned catalyst/sentiment from features/catalyst_builder + document_scores
CATALYST_FEATURES_EST = 12  # sentiment scores, doc counts, catalyst flags
MACRO_FEATURES = 7  # VIX, DGS10, etc. (market-wide, repeated per row)
INTRADAY_DAILY_AGG = 9  # from send_to_mira.py mean/last/std x 3 metrics

# News/sentiment tables
PLANNED_SENTIMENT_COLS = 15  # rolling sentiment, news volume, gdelt tone, etc.


def main() -> None:
    if not DB.exists():
        print(f"ERROR: {DB} not found")
        return

    con = sqlite3.connect(DB)
    tables = [
        r[0]
        for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    ]
    print("=" * 60)
    print("market.db inventory")
    print("=" * 60)
    counts: dict[str, int] = {}
    for t in tables:
        try:
            n = con.execute(f"SELECT COUNT(*) FROM [{t}]").fetchone()[0]
            counts[t] = n
            print(f"  {t:42} {n:>12,}")
        except Exception as exc:
            print(f"  {t:42} ERROR {exc}")

    symbols = con.execute(
        "SELECT COUNT(*) FROM symbols WHERE ticker NOT LIKE 'SYNTH_%'"
    ).fetchone()[0]
    bars = con.execute(
        """
        SELECT COUNT(*) AS rows, COUNT(DISTINCT b.symbol_id) AS syms,
               MIN(b.trade_date) AS d0, MAX(b.trade_date) AS d1
        FROM bars_daily b JOIN symbols s ON b.symbol_id=s.symbol_id
        WHERE s.ticker NOT LIKE 'SYNTH_%'
        """
    ).fetchone()
    trading_days = con.execute(
        """
        SELECT COUNT(DISTINCT trade_date) FROM bars_daily b
        JOIN symbols s ON b.symbol_id=s.symbol_id WHERE s.ticker NOT LIKE 'SYNTH_%'
        """
    ).fetchone()[0]

    # Per-table detail for enrichment sources
    print("\n" + "=" * 60)
    print("enrichment source detail")
    print("=" * 60)

    def _q(sql: str, label: str) -> None:
        try:
            row = con.execute(sql).fetchone()
            print(f"  {label}: {row}")
        except Exception as exc:
            print(f"  {label}: (table missing) {exc}")

    _q("SELECT COUNT(*), COUNT(DISTINCT ticker) FROM market_metric_observations", "market_metric_observations")
    _q("SELECT COUNT(DISTINCT metric_id) FROM market_metric_observations", "distinct metrics")
    _q("SELECT COUNT(*), COUNT(DISTINCT series_id) FROM macro_observations", "macro_observations")
    _q("SELECT COUNT(*), COUNT(DISTINCT ticker) FROM raw_documents", "raw_documents (news)")
    _q("SELECT COUNT(*), COUNT(DISTINCT ticker) FROM document_scores", "document_scores")
    _q("SELECT COUNT(*), COUNT(DISTINCT ticker) FROM catalyst_events", "catalyst_events")
    _q("SELECT COUNT(*) FROM stock_feature_snapshots", "stock_feature_snapshots")
    _q("SELECT COUNT(*) FROM ml_event_features_v1", "ml_event_features_v1")

    con.close()

    panel_rows_500 = CURRENT_500_ROWS
    panel_rows_901 = CURRENT_901_ROWS
    max_theoretical = symbols * trading_days

    print("\n" + "=" * 60)
    print("panel row estimates")
    print("=" * 60)
    print(f"  symbols (real):           {symbols:,}")
    print(f"  trading days in DB:       {trading_days:,}")
    print(f"  bars_daily rows:          {bars[0]:,} ({bars[1]} symbols, {bars[2]} → {bars[3]})")
    print(f"  max theoretical panel:    {max_theoretical:,}  (symbols × days)")
    print(f"  current 500-panel rows:   {panel_rows_500:,}")
    print(f"  current 901-panel rows:   {panel_rows_901:,}")
    print(f"  avg rows/symbol (901):    {panel_rows_901 / symbols:,.0f}")

    # Column / size estimates
    scenarios = [
        ("Current technical only", CURRENT_COLS),
        ("+ stock_feature_snapshots (full)", CURRENT_COLS + SNAPSHOT_NUMERIC_FEATURES),
        ("+ macro (7 series, as-of joined)", CURRENT_COLS + SNAPSHOT_NUMERIC_FEATURES + MACRO_FEATURES),
        ("+ intraday daily aggregates", CURRENT_COLS + SNAPSHOT_NUMERIC_FEATURES + MACRO_FEATURES + INTRADAY_DAILY_AGG),
        ("+ catalyst/sentiment (planned)", CURRENT_COLS + SNAPSHOT_NUMERIC_FEATURES + MACRO_FEATURES + INTRADAY_DAILY_AGG + PLANNED_SENTIMENT_COLS),
        ("Full wide export (all planned)", CURRENT_COLS + SNAPSHOT_NUMERIC_FEATURES + MACRO_FEATURES + INTRADAY_DAILY_AGG + PLANNED_SENTIMENT_COLS + CATALYST_FEATURES_EST),
    ]

    bytes_per_cell = 8  # float64 CSV ~8-12 chars avg
    csv_overhead = 1.35  # commas, text cols, ticker, date

    print("\n" + "=" * 60)
    print("size estimates (CSV on disk)")
    print("=" * 60)
    print(f"{'Scenario':<45} {'Cols':>5} {'500 tickers':>14} {'901 tickers':>14}")
    print("-" * 80)

    for name, ncols in scenarios:
        for nrows, label in [(panel_rows_500, "500"), (panel_rows_901, "901")]:
            raw_bytes = nrows * ncols * bytes_per_cell * csv_overhead
            mb = raw_bytes / (1024 * 1024)
            if label == "500":
                mb500 = mb
            else:
                mb901 = mb
        print(f"{name:<45} {ncols:>5} {mb500:>12.0f} MB {mb901:>12.0f} MB")

    # Parquet is typically 3-5x smaller
    print("\n" + "=" * 60)
    print("parquet estimate (typical 4× smaller than CSV)")
    print("=" * 60)
    full_cols = scenarios[-1][1]
    for label, nrows, csv_mb in [("500", panel_rows_500, CURRENT_500_MB), ("901", panel_rows_901, CURRENT_901_MB)]:
        scale = csv_mb / CURRENT_COLS
        full_csv = scale * full_cols
        full_parquet = full_csv / 4
        print(f"  {label} tickers full panel: CSV ~{full_csv:,.0f} MB ({full_csv/1024:.1f} GB), Parquet ~{full_parquet:,.0f} MB ({full_parquet/1024:.1f} GB)")

    # RAM during load
    print("\n" + "=" * 60)
    print("RAM estimate (pandas load, float64)")
    print("=" * 60)
    for label, nrows in [("500", panel_rows_500), ("901", panel_rows_901)]:
        ram_gb = nrows * full_cols * 8 / (1024**3)
        print(f"  {label} tickers: ~{ram_gb:.1f} GB in memory")

    # News/sentiment growth if backfilled
    docs = counts.get("raw_documents", 0)
    print("\n" + "=" * 60)
    print("sentiment / news backfill note")
    print("=" * 60)
    print(f"  raw_documents today: {docs:,}")
    if docs == 0:
        print("  No news/sentiment in DB yet — planned via GDELT + document_scores.")
        print("  If backfilled at ~5 articles/day/ticker × 901 × 1000 days:")
        est_docs = 5 * 901 * 1000
        print(f"    ~{est_docs:,} documents (storage in DB: ~50-200 MB)")
        print("    Aggregated to daily features: +15 cols, does NOT multiply row count")
    else:
        print("  Sentiment aggregates join to existing panel rows (same row count).")

    print("\n" + "=" * 60)
    print("recommendation")
    print("=" * 60)
    print("  • Keep panel as Parquet (not CSV) for 500+ tickers")
    print("  • Store in DuckDB or partitioned Parquet by year for MIRA acquire/records")
    print("  • Full 901 × ~100 features ≈ 1-1.5 GB CSV / ~250-400 MB Parquet / ~2-3 GB RAM")


if __name__ == "__main__":
    main()