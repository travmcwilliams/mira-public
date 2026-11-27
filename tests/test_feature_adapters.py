"""Tests for Tier 4-5 adapters and the datacenter_battery catalog wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from core import feature_adapters as fa
from core import feature_bridge as fb

PACK = Path(__file__).resolve().parents[1] / "packs" / "feature_catalog.datacenter_battery.yaml"


# --- pure adapter behavior --------------------------------------------------

def test_llm_categorical_parses_strict_json(monkeypatch):
    monkeypatch.setattr("core.llm.generate",
                        lambda *a, **k: '{"label": "bullish", "confidence": 0.9}')
    adapter = fa.make_llm_categorical_adapter(("bullish", "neutral", "bearish"), provider="ollama")
    value, conf = adapter("Classify tone.", "great quarter, huge capacity expansion")
    assert value == "bullish"
    assert conf == 0.9


def test_llm_categorical_keyword_fallback(monkeypatch):
    monkeypatch.setattr("core.llm.generate", lambda *a, **k: "Overall this reads bearish to me.")
    adapter = fa.make_llm_categorical_adapter(("bullish", "neutral", "bearish"), provider="ollama")
    value, conf = adapter("Classify tone.", "text")
    assert value == "bearish"
    assert 0.0 < conf < 1.0  # lower-confidence fallback


def test_llm_categorical_failure_is_gated_not_raised(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no model")
    monkeypatch.setattr("core.llm.generate", boom)
    adapter = fa.make_llm_categorical_adapter(("bullish", "neutral", "bearish"), provider="ollama")
    value, conf = adapter("Classify tone.", "text")
    assert conf == 0.0  # -> post-gate drops it, no exception escapes


def test_llm_text_adapter(monkeypatch):
    monkeypatch.setattr("core.llm.generate", lambda *a, **k: "  The company doubled capacity. ")
    adapter = fa.make_llm_text_adapter(provider="ollama", confidence=0.8)
    value, conf = adapter("Summarize.", "text")
    assert value == "The company doubled capacity."
    assert conf == 0.8


def test_llm_text_adapter_empty_is_dropped(monkeypatch):
    monkeypatch.setattr("core.llm.generate", lambda *a, **k: "   ")
    adapter = fa.make_llm_text_adapter(provider="ollama")
    _, conf = adapter("Summarize.", "text")
    assert conf == 0.0


def test_embedding_adapter_is_deterministic_and_normalized():
    adapter = fa.make_embedding_adapter(dim=32)
    v1, c1 = adapter("battery storage capacity data center")
    v2, _ = adapter("battery storage capacity data center")
    assert c1 == 1.0
    assert v1 == v2                       # deterministic
    assert v1["dim"] == 32
    norm = sum(x * x for x in v1["vector"]) ** 0.5
    assert abs(norm - 1.0) < 1e-6         # unit-normalized


def test_echo_adapter_supports_both_call_conventions():
    adapter = fa.make_echo_adapter("bullish", 0.9)
    assert adapter("prompt", "text") == ("bullish", 0.9)  # llm convention
    assert adapter("text") == ("bullish", 0.9)            # ner/embedding convention


def test_build_adapters_keys():
    adapters = fa.build_adapters(provider="ollama")
    assert set(adapters) == {"news_tone", "claim_summary", "doc_embedding"}
    adapters = fa.build_adapters(provider="ollama", include_embedding=False)
    assert "doc_embedding" not in adapters


# --- integration: the wired Tier 4-5 path through OMLi ----------------------

def _omli() -> bool:
    try:
        fb.resolve_omli_root()
        return True
    except RuntimeError:
        return False


_DOC = ("Report date 2026-01-15. The facility adds 500 MWh of battery storage and "
        "targets a PUE of 1.2 across the data center. Capex is $2.5 billion.")


@pytest.mark.skipif(not _omli(), reason="OMLi hub not found")
def test_catalog_pack_loads_in_omli():
    root = fb.resolve_omli_root()
    import sys
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from omli.features.catalog import load_catalog
    cat = load_catalog(PACK)
    assert "datacenter_battery_report" in cat.doc_types()
    keys = {f.feature_key for f in cat.features_for("datacenter_battery_report")}
    assert {"capacity_mwh", "pue", "news_tone", "claim_summary", "doc_embedding"} <= keys


@pytest.mark.skipif(not _omli(), reason="OMLi hub not found")
def test_tier45_features_pass_and_fail_the_gate(tmp_path):
    # High-confidence adapters -> Tier 4-5 rows land alongside deterministic ones.
    adapters = {
        "news_tone": fa.make_echo_adapter("bullish", 0.9),          # >= min_confidence 0.65
        "claim_summary": fa.make_echo_adapter("Adds 500 MWh storage.", 0.9),  # >= 0.70
        "doc_embedding": fa.make_embedding_adapter(dim=16),
    }
    result = fb.sense_source(
        doc_type="datacenter_battery_report", catalog_path=PACK,
        source_id="wired-1", content=_DOC, store_path=tmp_path / "s.jsonl",
        adapters=adapters, model_version="echo@test",
    )
    keys = set(result["feature_keys"])
    assert result["status"] == "completed"
    assert result["llm_gate_open"] is True
    assert {"capacity_mwh", "pue", "report_date"} <= keys       # Tier 0-3
    assert {"news_tone", "claim_summary", "doc_embedding"} <= keys  # Tier 4-5 wired

    # Below-threshold confidence -> the post-gate drops those features.
    low = {
        "news_tone": fa.make_echo_adapter("bullish", 0.10),
        "claim_summary": fa.make_echo_adapter("weak", 0.10),
    }
    result2 = fb.sense_source(
        doc_type="datacenter_battery_report", catalog_path=PACK,
        source_id="wired-2", content=_DOC, store_path=tmp_path / "s2.jsonl",
        adapters=low,
    )
    keys2 = set(result2["feature_keys"])
    assert "news_tone" not in keys2
    assert "claim_summary" not in keys2
    assert "capacity_mwh" in keys2  # deterministic still present
