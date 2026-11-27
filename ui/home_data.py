"""Pure data assembly for the Home landing — no Streamlit imports.

Feeds the hero/stat-row/latest-card/recent-grid; everything degrades to
zeros/None so a fresh install renders a sensible empty state.
"""

from __future__ import annotations

from typing import Any

from core.project import list_project_index


def get_home_summary() -> dict[str, Any]:
    index = list_project_index()

    latest: dict[str, Any] | None = None
    if index:
        e = index[0]
        latest = {
            "id": e["id"],
            "name": e["name"],
            "updated_at": e.get("updated_at"),
            "task_type": e.get("task_type"),
            "n_stages_done": len(e.get("completed_stages") or []),
        }

    record_count = 0
    try:
        from core.acquire_bridge import get_acquire_status

        record_count = int(get_acquire_status().get("record_count") or 0)
    except Exception:
        pass  # acquire DB locked/missing — stat shows 0

    n_campaigns = 0
    campaign_done = None
    try:
        from core.campaign_status import load_campaign_status

        manifest = load_campaign_status()["manifest"]
        if manifest:
            n_campaigns = 1
            campaign_done = bool(manifest.get("done"))
    except Exception:
        pass

    return {
        "n_projects": len(index),
        "latest": latest,
        "recent": index[:6],
        "record_count": record_count,
        "n_campaigns": n_campaigns,
        "campaign_done": campaign_done,
    }
