"""Campaigns page — the news-campaign's first GUI surface.

Everything renders from `core.campaign_status.load_campaign_status()`
(manifest-first, always readable); live DuckDB stats are best-effort and the
page states plainly when the store is busy with a running CLI campaign.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from core.campaign_status import load_campaign_status, try_db_stats


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n / 1:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} GB"


def render_campaigns_page() -> None:
    st.title("Campaigns")
    st.caption("Long-run scrape campaigns (Wayback news). Driven by "
               "`scripts/news_campaign.py`; every CLI invocation refreshes the "
               "manifest this page reads.")

    status = load_campaign_status()
    manifest = status["manifest"]

    if manifest is None:
        st.info("No campaign found yet — `var/news_campaign/manifest.json` is missing. "
                "Start one with `python scripts/news_campaign.py run`.")
        return

    # --- status header --------------------------------------------------------
    badges = []
    badges.append("✅ **done**" if manifest.get("done") else "🏃 **in progress**")
    if manifest.get("throttled"):
        badges.append("🛑 **throttled** (archive.org refused service; cool down)")
    if manifest.get("last_error"):
        badges.append(f"⚠️ last error: `{str(manifest['last_error'])[:160]}`")
    st.markdown(f"### {manifest.get('campaign', 'campaign')} — " + " · ".join(badges))
    st.caption(f"manifest generated {manifest.get('generated_at', '?')} "
               f"(last invocation took {manifest.get('elapsed_s', '?')}s)")

    # --- chunk progress --------------------------------------------------------
    chunks = manifest.get("chunks") or {}
    total = int(chunks.get("total") or 0)
    scraped = int(chunks.get("scraped") or 0)
    if total:
        st.progress(scraped / total,
                    text=f"chunks: {scraped:,}/{total:,} scraped  ·  "
                         f"{int(chunks.get('pending') or 0):,} pending  ·  "
                         f"{int(chunks.get('failed') or 0):,} failed  ·  "
                         f"{int(chunks.get('skipped') or 0):,} skipped")

    span = manifest.get("date_span") or [None, None]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Articles", f"{int(manifest.get('articles_total') or 0):,}")
    c2.metric("Awaiting FinBERT", f"{int(manifest.get('articles_unscored_finbert') or 0):,}")
    c3.metric("Coverage from", str(span[0] or "—"))
    c4.metric("Coverage to", str(span[1] or "—"))

    # --- live DB stats (best-effort) -------------------------------------------
    db_stats = try_db_stats(status["db_path"])
    if db_stats is None:
        st.info("Article store (DuckDB) is busy — a campaign process is likely "
                "running. Showing manifest.json state, which is refreshed after "
                "every CLI invocation.")
    else:
        st.caption(f"live store: {db_stats['articles']:,} articles "
                   f"({db_stats['date_min']} .. {db_stats['date_max']}), "
                   f"{db_stats['unscored_finbert']:,} unscored")

    # --- breakdowns --------------------------------------------------------------
    col_outlet, col_ticker = st.columns(2)
    with col_outlet:
        st.subheader("Articles by outlet")
        per_outlet = manifest.get("per_outlet_articles") or {}
        if per_outlet:
            df = (pd.DataFrame(per_outlet.items(), columns=["outlet", "articles"])
                  .sort_values("articles", ascending=False))
            st.dataframe(df, use_container_width=True, hide_index=True, height=280)
        else:
            st.caption("nothing scraped yet")
    with col_ticker:
        st.subheader("Ticker coverage (days with news)")
        per_ticker = manifest.get("per_ticker_coverage_days") or {}
        if per_ticker:
            df = (pd.DataFrame(per_ticker.items(), columns=["ticker", "days"])
                  .sort_values("days", ascending=False))
            st.dataframe(df, use_container_width=True, hide_index=True, height=280)
        else:
            st.caption("no ticker matches yet")

    # --- runs history --------------------------------------------------------------
    if status["runs"]:
        st.subheader("Invocation history")
        runs_df = pd.DataFrame(status["runs"])
        lead = [c for c in ("ts", "verb", "elapsed_s", "throttled", "last_error")
                if c in runs_df.columns]
        rest = [c for c in runs_df.columns if c not in lead]
        st.dataframe(runs_df[lead + rest], use_container_width=True,
                     hide_index=True, height=240)

    # --- exports --------------------------------------------------------------------
    if status["export_files"]:
        st.subheader("Exports")
        for name, path in status["export_files"].items():
            p = Path(path)
            stat = p.stat()
            mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
            with st.expander(f"{name}  ·  {_fmt_size(stat.st_size)}  ·  "
                             f"{mtime:%Y-%m-%d %H:%M} UTC"):
                st.download_button("Download", data=p.read_bytes(), file_name=name,
                                   key=f"dl_{name}")
                try:
                    if p.suffix.lower() == ".csv":
                        st.dataframe(pd.read_csv(p, nrows=200),
                                     use_container_width=True, height=300)
                        st.caption("first 200 rows")
                    elif p.suffix.lower() == ".json":
                        st.json(json.loads(p.read_text(encoding="utf-8")))
                except Exception as exc:
                    st.caption(f"preview unavailable: {exc}")
