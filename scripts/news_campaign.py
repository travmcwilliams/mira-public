"""Entry point for the long-run Wayback news campaign.

``acquire/`` is a sys.path *root* (no top-level package), matching mira's
``core.acquire_bridge.ensure_acquire_env`` convention — so we put it on the path
and import the ``news`` package from there.

    python scripts/news_campaign.py plan --outlets core
    python scripts/news_campaign.py run  --time-budget-s 3000
    python scripts/news_campaign.py status --json
"""

from __future__ import annotations

import sys
from pathlib import Path

_ACQUIRE = Path(__file__).resolve().parents[1] / "acquire"
if str(_ACQUIRE) not in sys.path:
    sys.path.insert(0, str(_ACQUIRE))

from news.campaign import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
