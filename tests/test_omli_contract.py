"""The contract OMLi's bridge/producer packs rely on (OMLi packs/bridge_targets.yaml,
packs/producers.yaml): metrics.json names its backend, --through is validated like
--from-stage, and `investigate --out` writes the consolidated frame to a CSV."""

from __future__ import annotations

import argparse
import json

import pandas as pd

import mira_cli
from core.data_loader import detect_schema
from core.pipeline import Pipeline
from core.project import Project
from core.stage_settings import get_stage_settings


def _regression_project():
    project = Project.create(name="contract", task_type="regression")
    df = pd.DataFrame({"a": [float(i) for i in range(30)],
                       "b": [float(i % 7) for i in range(30)],
                       "y": [2.0 * i + (i % 3) for i in range(30)]})
    project.set_raw_data(df)
    project.meta["schema"] = detect_schema(df)
    project.meta["target_column"] = "y"
    project.save_meta()
    return project


def test_metrics_json_names_its_backend(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = _regression_project()
    pipe = Pipeline(project)
    for stage in ("profile", "clean", "feature_eng", "feature_select", "data_prep",
                  "model", "evaluate"):
        res = pipe.run_stage(stage, get_stage_settings(project, stage))
        assert res.status == "success", f"{stage}: {res.error}"
    metrics = json.loads(project.artifact_path("eval", "metrics.json").read_text(encoding="utf-8"))
    assert metrics["backend"] in ("sklearn", "pycaret")
    assert metrics["backend"] == res.summary["backend"]


def test_unknown_through_is_rejected_before_any_stage_runs(capsys):
    results, code = mira_cli._run_pipeline(None, from_stage="clean", until=None,
                                           through="evalute")
    assert (results, code) == ([], 1)
    assert "unknown --through: evalute" in capsys.readouterr().err


def test_through_before_from_stage_is_rejected(capsys):
    results, code = mira_cli._run_pipeline(None, from_stage="evaluate", until=None,
                                           through="clean")
    assert (results, code) == ([], 1)
    assert "comes before --from-stage" in capsys.readouterr().err


def test_investigate_out_writes_the_consolidated_csv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import core.investigate as inv

    def _discover(topic, queries, fields, *, prefer=None, target_n=100):
        return {"provider": "fake", "topic": topic, "n_raw": 1,
                "candidates": [{"url": "http://a.test/d.csv", "title": "A",
                                "data_url": "http://a.test/d.csv"}]}

    real = inv.run_investigation
    monkeypatch.setattr(inv, "run_investigation", lambda *a, **k: real(
        *a, **k, discover_fn=_discover,
        scrape_fn=lambda c, f: pd.DataFrame({"Revenue": [1, 2], "Region": ["x", "y"]})))

    out = tmp_path / "boards" / "out.csv"
    args = argparse.Namespace(goal="widget revenue", mode="explore", planner="offline",
                              model=None, prefer=None, target_n=10, max_scrape=5,
                              time_budget=5.0, no_create=True, json=True, out=str(out))
    assert mira_cli.cmd_investigate(args) == 0
    frame = pd.read_csv(out)
    assert len(frame) == 2 and "revenue" in [c.lower().strip() for c in frame.columns]


def test_investigate_out_with_no_rows_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import core.investigate as inv

    real = inv.run_investigation
    monkeypatch.setattr(inv, "run_investigation", lambda *a, **k: real(
        *a, **k,
        discover_fn=lambda *x, **y: {"provider": "fake", "topic": "t", "n_raw": 0,
                                     "candidates": []},
        scrape_fn=lambda c, f: pd.DataFrame()))
    out = tmp_path / "out.csv"
    args = argparse.Namespace(goal="nothing", mode="explore", planner="offline",
                              model=None, prefer=None, target_n=10, max_scrape=5,
                              time_budget=5.0, no_create=True, json=True, out=str(out))
    assert mira_cli.cmd_investigate(args) == 1
    assert not out.exists()
