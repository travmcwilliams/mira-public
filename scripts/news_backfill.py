"""Entry point for the Wayback news backfill.

``acquire/`` is a sys.path *root* (no top-level package), matching mira's
``core.acquire_bridge.ensure_acquire_env`` convention — so we put it on the path
and import the ``news`` package from there.

    python scripts/news_backfill.py --outlets cnbc,nyt_business \
        --start 2021-06-15 --end 2026-06-15 --out data/sample/news_wayback.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

_ACQUIRE = Path(__file__).resolve().parents[1] / "acquire"
if str(_ACQUIRE) not in sys.path:
    sys.path.insert(0, str(_ACQUIRE))

from news.backfill import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
