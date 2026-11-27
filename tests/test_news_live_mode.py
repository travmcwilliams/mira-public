"""Live outlet mode routes through the OMLi governed fetch path (robots honored).

No network anywhere: the transport is injected in every test, and robots.txt bodies are
supplied as fixtures. What is asserted is the *policy*, not the plumbing — that a live
outlet cannot be declared without a reviewed policy block, that robots is obeyed, and
that an unreadable robots.txt denies rather than allows.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from acquire.news import fetch_bridge
from acquire.news.campaign import load_outlets

pytest.importorskip("omli.fetch.governed", reason="requires the OMLi hub on sys.path")


def _transport(status: int = 200, text: str = "", robots_body: str = "", robots_status: int = 200):
    """A GET-only fake. Serves /robots.txt separately from the page."""
    from omli.fetch.governed import TransportResponse

    def get(url: str, user_agent: str, timeout: float = 30.0):
        if url.endswith("/robots.txt"):
            return TransportResponse(status=robots_status, text=robots_body)
        return TransportResponse(status=status, text=text)

    return get


def _live_spec(**overrides):
    spec = {
        "feeds": ["https://example.com/feed"],
        "mode": "live",
        "policy": {
            "legitimacy": "public",
            "user_agent": "example-research-bot/1.0 (+https://example.com/bot)",
            "max_pages_per_run": 50,
            "min_interval_seconds": 2,
            "tos_verified_at": "2026-07-23",
        },
    }
    spec["policy"].update(overrides)
    return spec


# ------------------------------------------------------------------ registry validation


def _write_outlets(tmp_path: Path, outlets: dict) -> Path:
    p = tmp_path / "outlets.json"
    p.write_text(json.dumps({"version": 1, "outlets": outlets}), encoding="utf-8")
    return p


def test_wayback_outlet_still_loads_without_a_policy(tmp_path):
    path = _write_outlets(tmp_path, {"reuters": {"feeds": ["https://x/feed"], "mode": "wayback"}})
    assert "reuters" in load_outlets(path)["outlets"]


def test_live_outlet_without_a_policy_is_refused(tmp_path):
    path = _write_outlets(tmp_path, {"x": {"feeds": ["https://x/feed"], "mode": "live"}})
    with pytest.raises(ValueError, match="requires a 'policy' block"):
        load_outlets(path)


def test_live_outlet_missing_one_policy_field_names_it(tmp_path):
    spec = _live_spec()
    del spec["policy"]["tos_verified_at"]
    path = _write_outlets(tmp_path, {"x": spec})
    with pytest.raises(ValueError, match="tos_verified_at"):
        load_outlets(path)


def test_live_outlet_with_a_full_policy_loads(tmp_path):
    path = _write_outlets(tmp_path, {"x": _live_spec()})
    assert load_outlets(path)["outlets"]["x"]["mode"] == "live"


def test_unknown_mode_is_still_refused(tmp_path):
    path = _write_outlets(tmp_path, {"x": {"feeds": ["https://x/f"], "mode": "scrape"}})
    with pytest.raises(ValueError, match="expected one of"):
        load_outlets(path)


# ------------------------------------------------------------------------ robots honored


def test_allowed_path_fetches():
    policy = fetch_bridge.build_policy("x", _live_spec())
    out = fetch_bridge.fetch_live(
        "https://example.com/news", policy,
        transport=_transport(text="hello", robots_body="User-agent: *\nAllow: /"))
    assert out.ok and out.body == "hello"


def test_disallowed_path_is_gated_before_the_transport_runs():
    policy = fetch_bridge.build_policy("x", _live_spec())
    calls = []

    def counting(url, ua, timeout=30.0):
        calls.append(url)
        return _transport(robots_body="User-agent: *\nDisallow: /news")(url, ua, timeout)

    out = fetch_bridge.fetch_live("https://example.com/news", policy, transport=counting)
    assert not out.ok
    assert out.attempts == 0, "the gate must refuse before any page request"
    assert not any(c.endswith("/news") for c in calls)


def test_unreadable_robots_denies_rather_than_assuming_permission():
    """A 5xx on robots.txt proves nothing — it must not be read as permission."""
    policy = fetch_bridge.build_policy("x", _live_spec())
    out = fetch_bridge.fetch_live(
        "https://example.com/news", policy,
        transport=_transport(robots_status=503))
    assert not out.ok


def test_absent_robots_allows():
    """A 404 proves the site published no restrictions."""
    policy = fetch_bridge.build_policy("x", _live_spec())
    out = fetch_bridge.fetch_live(
        "https://example.com/news", policy,
        transport=_transport(text="ok", robots_status=404))
    assert out.ok


def test_source_refusal_stops_the_source_for_the_run():
    policy = fetch_bridge.build_policy("x", _live_spec())
    out = fetch_bridge.fetch_live(
        "https://example.com/news", policy,
        transport=_transport(status=403, robots_body="User-agent: *\nAllow: /"))
    assert not out.ok and out.stop_source is True


def test_stale_tos_verification_blocks_the_fetch():
    policy = fetch_bridge.build_policy(
        "x", _live_spec(tos_verified_at="2020-01-01", tos_max_age_days=30))
    out = fetch_bridge.fetch_live(
        "https://example.com/news", policy,
        transport=_transport(text="ok", robots_body="User-agent: *\nAllow: /"))
    assert not out.ok
    assert out.attempts == 0
