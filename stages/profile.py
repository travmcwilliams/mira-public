"""
stages/profile.py

ydata-profiling wrapper.

Generates a rich HTML profiling report and saves it under the project's artifacts.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.pipeline import StageResult
from core.project import Project


def default_settings(project: Project) -> dict[str, Any]:
    """Default settings for profiling stage."""
    return {
        "minimal_threshold": 100,  # switch to minimal=True if more columns than this
        "title": None,  # defaults to project name
    }


def run(project: Project, df: pd.DataFrame | None, settings: dict[str, Any]) -> StageResult:
    """
    Generate ydata-profiling report.
    - Uses minimal mode for wide datasets to keep it fast.
    - Saves HTML to artifacts/profile_report.html
    """
    if df is None or len(df) == 0:
        return StageResult(
            status="error", error="No data available for profiling. Upload data first."
        )

    try:
        from ydata_profiling import ProfileReport
    except ImportError as e:
        return StageResult(
            status="error",
            error=f"ydata-profiling not installed: {e}. Run: pip install ydata-profiling",
        )

    minimal = len(df.columns) > settings.get("minimal_threshold", 100)
    title = settings.get("title") or project.meta.get("name", "Dataset Profile")
    explorative = bool(settings.get("explorative", True)) and not minimal

    report = ProfileReport(
        df,
        minimal=minimal,
        title=title,
        explorative=explorative,
    )

    out_path = project.artifact_path("profile_report.html")
    report.to_file(out_path)

    summary = {
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "minimal": bool(minimal),
        "report_path": str(out_path.relative_to(project.root))
        if out_path.is_relative_to(project.root)
        else str(out_path),
    }

    return StageResult(
        status="success",
        output_df=df,  # profile does not transform data
        artifacts=[out_path],
        summary=summary,
    )


def render_ui(
    project: Project, settings: dict[str, Any], last_result: StageResult | None
) -> dict[str, Any]:
    import streamlit as st

    settings["minimal_threshold"] = st.slider(
        "Minimal mode if columns exceed",
        min_value=20,
        max_value=500,
        value=int(settings.get("minimal_threshold", 100)),
        help="Wide datasets use faster minimal profiling.",
    )
    settings["title"] = st.text_input(
        "Report title",
        value=settings.get("title") or project.meta.get("name", "Dataset Profile"),
    )
    settings["explorative"] = st.checkbox(
        "Explorative mode (when not minimal)",
        value=bool(settings.get("explorative", True)),
    )
    return settings
