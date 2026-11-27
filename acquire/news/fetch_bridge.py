"""Bridge between mira's acquire layer and the OMLi governed fetch path (``omli/fetch/``).

Live collection is refused by ``load_outlets`` unless the outlet routes through here. That
is deliberate: mira's outlet registry has said since it was written that "live scraping
requires robots.txt handling, which is deliberately not implemented" — and the answer is
not to implement a second one, it is to use the hub's (Primitive 1: the core/pack seam).

The hub owns four things mira does not re-implement:

  * ``omli.fetch.robots``   — robots.txt parsing, fail-closed. A 404 proves the site
    published no restrictions, so it allows; a timeout or 5xx proves nothing, so it
    denies. Treating our own failure to check as permission is the bug this prevents.
  * ``omli.fetch.policy``   — the per-source catalog row: legitimacy tag, user agent,
    page budget, min interval, and a ToS verification that goes stale.
  * ``omli.fetch.gate``     — the deterministic pre-gate (Primitive 2).
  * ``omli.fetch.governed`` — one attempt class; a refusal (401/403/429) stops that
    source for the run and is never retried under a different identity.

The hub is resolved explicitly through mira's existing ``core.feature_bridge`` resolver
rather than an ambient ``import omli`` — there can be more than one omli checkout on
``sys.path`` and only the registered hub is authoritative.
"""

from __future__ import annotations

import datetime as dt
import sys
import urllib.error
import urllib.request
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

from core.feature_bridge import resolve_omli_root

# Fields an outlet must declare before it may be fetched live. Each maps onto a
# FetchPolicy field; naming them here keeps the requirement visible at the seam.
REQUIRED_POLICY_FIELDS = ("legitimacy", "user_agent", "max_pages_per_run",
                          "min_interval_seconds", "tos_verified_at")


def _ensure_hub_on_path():
    root = resolve_omli_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _hub():
    """Import the hub's fetch modules, putting the registered hub on sys.path first."""
    _ensure_hub_on_path()
    from omli.fetch import gate, governed, policy, robots
    return gate, governed, policy, robots


def validate_policy_block(outlet: str, spec: Mapping[str, Any]) -> Mapping[str, Any]:
    """Check a live outlet declares a complete ``policy`` block. Returns it, or raises.

    Pure and hub-free on purpose: reading the outlet registry must not require the OMLi
    hub to be resolvable (it is not, on a CI runner). Only actually *fetching* needs the
    hub — see ``build_policy`` / ``fetch_live``. This is what ``load_outlets`` calls.
    """
    block = spec.get("policy")
    if not isinstance(block, Mapping):
        raise ValueError(
            f"outlet {outlet!r}: mode 'live' requires a 'policy' block declaring "
            f"{list(REQUIRED_POLICY_FIELDS)}")
    missing = [f for f in REQUIRED_POLICY_FIELDS if block.get(f) in (None, "")]
    if missing:
        raise ValueError(f"outlet {outlet!r}: policy is missing {missing}")
    return block


def build_policy(outlet: str, spec: Mapping[str, Any]):
    """Turn an outlet's ``policy`` block into a hub ``FetchPolicy``. Fails loudly.

    The block is DATA in outlets.json — mira names no thresholds here (Primitive 1).
    Needs the OMLi hub (it constructs the hub's FetchPolicy), so it runs at fetch time,
    never at registry-load time.
    """
    block = validate_policy_block(outlet, spec)
    _, _, policy_mod, _ = _hub()

    verified = block.get("tos_verified_at")
    if isinstance(verified, str):
        verified = dt.date.fromisoformat(verified)

    return policy_mod.FetchPolicy(
        source_id=outlet,
        legitimacy=str(block["legitimacy"]),
        user_agent=str(block["user_agent"]),
        max_pages_per_run=int(block["max_pages_per_run"]),
        min_interval_seconds=float(block["min_interval_seconds"]),
        tos_verified_at=verified,
        tos_max_age_days=int(block.get("tos_max_age_days", 365)),
        robots_required=bool(block.get("robots_required", True)),
    )


def _default_transport(url: str, user_agent: str, timeout: float = 30.0):
    """Minimal urllib transport. Injected everywhere else so tests never touch the network."""
    _, governed_mod, _, _ = _hub()
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return governed_mod.TransportResponse(status=resp.status, text=body)
    except urllib.error.HTTPError as exc:
        return governed_mod.TransportResponse(status=exc.code, text="")


def load_robots(url: str, *, user_agent: str, transport=None, timeout: float = 30.0):
    """Fetch and parse ``/robots.txt`` for a URL's origin. Fail-closed on an unclear answer.

    Absent (404) allows; unavailable (timeout / 5xx / transport error) denies. That
    asymmetry is the hub's, not ours — see ``omli/fetch/robots.py``.
    """
    _, _, _, robots_mod = _hub()
    fetch = transport or _default_transport
    parts = urlsplit(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    try:
        response = fetch(robots_url, user_agent, timeout=timeout)
    except Exception:  # noqa: BLE001 — a failure to check is not permission
        return robots_mod.RobotsRules.of_status(robots_mod.ROBOTS_UNAVAILABLE)

    if 200 <= response.status < 300:
        return robots_mod.parse_robots(response.text)
    if response.status == 404:
        return robots_mod.RobotsRules.of_status(robots_mod.ROBOTS_ABSENT)
    return robots_mod.RobotsRules.of_status(robots_mod.ROBOTS_UNAVAILABLE)


def fetch_live(
    url: str,
    policy,
    *,
    robots=None,
    transport=None,
    pages_fetched_this_run: int = 0,
    seconds_since_last_fetch: Optional[float] = None,
    max_attempts: int = 1,
    timeout: float = 30.0,
):
    """Fetch one live page through the hub's gate. Never raises for a fetch failure.

    Returns the hub's ``FetchOutcome``: ``ok``, ``body``, ``status``, ``reason`` and
    ``stop_source`` — the last of which the caller MUST honor for the rest of the run.
    """
    gate_mod, governed_mod, _, _ = _hub()
    rules = robots if robots is not None else load_robots(
        url, user_agent=policy.user_agent, transport=transport, timeout=timeout)
    request = gate_mod.FetchRequest(
        source_id=policy.source_id,
        url=url,
        pages_fetched_this_run=pages_fetched_this_run,
        seconds_since_last_fetch=seconds_since_last_fetch,
    )
    return governed_mod.fetch_governed(
        request, policy, rules, transport or _default_transport,
        max_attempts=max_attempts, timeout=timeout)
