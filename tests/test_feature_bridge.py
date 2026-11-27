"""Tests for the mira <-> OMLi feature-store bridge (core/feature_bridge.py).

The pure pieces (content hashing, store-JSONL -> wide pivot, consumer AutoML run) are
tested unconditionally. The Sensor round-trip is an integration test that skips cleanly
when the OMLi hub isn't present on this machine.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from core import feature_bridge as fb


def test_content_hash_is_stable_and_content_addressed():
    a = fb._content_hash("hello world")
    b = fb._content_hash(b"hello world")
    assert a == b  # str/bytes agree
    assert a.startswith("sha256:")
    assert fb._content_hash("hello world!") != a  # changed content -> new key


def test_build_document_shape():
    doc = fb.build_document(source_id="00001", content="abc", source_uri="http://x/y")
    assert doc["source_id"] == "00001"
    assert doc["source_uri"] == "http://x/y"
    assert doc["source_hash"] == fb._content_hash("abc")
    assert doc["text"] == "abc"
    assert "fetched_at" in doc


def _write_store_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _row(source_id, feature_key, *, version, value_numeric=None, value_text=None):
    return {
        "feature_key": feature_key,
        "value_numeric": value_numeric,
        "value_text": value_text,
        "value_categorical": None,
        "value_json": None,
        "provenance": {"source_id": source_id, "source_uri": f"http://s/{source_id}",
                       "source_version": version},
    }


def test_wide_from_store_jsonl_takes_latest_version(tmp_path):
    p = tmp_path / "store.jsonl"
    _write_store_jsonl(p, [
        _row("A", "cagr_pct", version=1, value_numeric=10.0),
        _row("A", "cagr_pct", version=2, value_numeric=12.5),   # newer wins
        _row("A", "market_size_usd", version=1, value_numeric=2.5e9),
        _row("B", "cagr_pct", version=1, value_numeric=7.0),
    ])
    wide = fb.wide_from_store_jsonl(p, index_by="source_id").set_index("source_id")

    assert wide.loc["A", "cagr_pct"] == 12.5           # latest source_version
    assert wide.loc["A", "market_size_usd"] == 2.5e9
    assert wide.loc["B", "cagr_pct"] == 7.0
    assert pd.isna(wide.loc["B"].get("market_size_usd"))  # absent feature -> NaN


def test_wide_from_store_jsonl_value_precedence(tmp_path):
    p = tmp_path / "store.jsonl"
    _write_store_jsonl(p, [_row("A", "label", version=1, value_text="bullish")])
    wide = fb.wide_from_store_jsonl(p, index_by="source_id").set_index("source_id")
    assert wide.loc["A", "label"] == "bullish"


def test_train_from_feature_vectors_runs_pipeline(tmp_path, monkeypatch):
    """Consumer end: a materialized wide table -> a mira AutoML run (temporal split)."""
    monkeypatch.chdir(tmp_path)

    n = 24
    wide = pd.DataFrame({
        "source_id": [f"s{i:02d}" for i in range(n)],
        "cagr_pct": [float((i * 3 + 5) % 11) for i in range(n)],
        "market_size_usd": [1e9 + (i % 5) * 1e7 for i in range(n)],
        "target": [i * 2.0 + (i % 3) for i in range(n)],
    })
    csv = tmp_path / "wide.csv"
    wide.to_csv(csv, index=False)

    summary = fb.train_from_feature_vectors(
        csv, target_column="target", task_type="regression", split_strategy="temporal"
    )

    assert summary["rows"] == n
    assert summary["split_strategy"] == "temporal"
    assert "model" in summary["completed_stages"], summary["final_stage_error"]


def test_train_rejects_missing_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "wide.csv"
    pd.DataFrame({"source_id": ["a", "b"], "x": [1.0, 2.0]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="target_column"):
        fb.train_from_feature_vectors(csv, target_column="nope")


# --- integration: requires the OMLi hub on this machine ---------------------


def _omli_available() -> bool:
    try:
        fb.resolve_omli_root()
        return True
    except RuntimeError:
        return False


@pytest.mark.skipif(not _omli_available(), reason="OMLi hub not found on this machine")
def test_sense_source_roundtrip_into_wide(tmp_path):
    """Sensor end: a document -> OMLi FeatureRows (persisted) -> pivot to a wide table."""
    root = fb.resolve_omli_root()
    catalog = root / "packs" / "feature_catalog.example.yaml"
    if not catalog.exists():
        pytest.skip("example feature catalog pack not present in hub")

    store_path = tmp_path / "features.jsonl"
    content = "The market size is $2.5 billion. Report date 2026-01-15. CAGR 12.5 %."
    result = fb.sense_source(
        doc_type="market_analysis",
        catalog_path=catalog,
        source_id="itest-001",
        content=content,
        store_path=store_path,
    )

    assert result["status"] == "completed", result["reason"]
    assert result["n_features"] >= 1
    assert store_path.exists()

    wide = fb.wide_from_store_jsonl(store_path, index_by="source_id")
    assert len(wide) == 1
    assert wide.iloc[0]["source_id"] == "itest-001"
