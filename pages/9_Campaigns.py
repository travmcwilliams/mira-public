"""MIRA — Campaigns: long-run scrape campaign status (project-independent)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.campaigns_page import render_campaigns_page  # noqa: E402

render_campaigns_page()
