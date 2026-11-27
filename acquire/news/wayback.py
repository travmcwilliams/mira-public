"""Internet Archive Wayback Machine client — CDX enumeration + raw snapshot fetch.

Two calls to archive.org:

  * ``cdx_snapshots`` hits the **CDX Server API** to list every capture of a URL in
    a date window. ``collapse='timestamp:8'`` yields at most one capture per day.
  * ``fetch_snapshot_raw`` fetches a specific capture using the ``id_`` modifier
    (``/web/<ts>id_/<url>``), which returns the **original bytes** as archived —
    no Wayback toolbar, no link rewriting — so downstream parsing sees the real feed.

Both are cached to disk (CDX responses + snapshot bodies), so a backfill is fully
reproducible and re-runnable at zero network cost. archive.org is politely paced
(min interval + exponential backoff on 429/5xx).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import requests

CDX_URL = "http://web.archive.org/cdx/search/cdx"
WEB_URL = "http://web.archive.org/web"
_UA = "mira-news-research/0.1 (personal research; +https://archive.org policy-compliant)"


@dataclass(frozen=True)
class Snapshot:
    timestamp: str        # YYYYMMDDhhmmss
    original: str         # the archived URL
    statuscode: str
    mimetype: str

    @property
    def date(self) -> str:
        return f"{self.timestamp[0:4]}-{self.timestamp[4:6]}-{self.timestamp[6:8]}"


class Wayback:
    """Paced, cached Wayback client."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        min_interval_s: float = 1.0,
        max_retries: int = 4,
        timeout_s: float = 45.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        (self.cache_dir / "cdx").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "snap").mkdir(parents=True, exist_ok=True)
        self._min_interval = min_interval_s
        self._max_retries = max_retries
        self._timeout = timeout_s
        self._last_call = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": _UA})

    # -- pacing / fetch with backoff -----------------------------------------

    def _throttle(self) -> None:
        wait = self._min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)

    def _get(self, url: str, params: dict[str, str] | None = None) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            self._throttle()
            try:
                r = self._session.get(url, params=params, timeout=self._timeout)
                self._last_call = time.monotonic()
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(min(60.0, 2.0 ** attempt))
                continue
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                # Honor an explicit Retry-After; otherwise exponential backoff.
                time.sleep(self._retry_wait(r.headers.get("Retry-After"), attempt))
                continue
            return r  # 4xx other than 429 -> caller decides
        if last_exc:
            raise last_exc
        return r

    # -- CDX enumeration ------------------------------------------------------

    def cdx_snapshots(
        self,
        url: str,
        start: str,
        end: str,
        *,
        collapse: str = "timestamp:8",
        limit: int = 3000,
        only_ok: bool = True,
    ) -> list[Snapshot]:
        """List captures of ``url`` between ``start`` and ``end`` (YYYY-MM-DD).

        ``collapse='timestamp:8'`` -> one capture per calendar day. Cached by
        (url, start, end, collapse, limit).
        """
        key = self._cache_key(f"{url}|{start}|{end}|{collapse}|{limit}")
        cache_f = self.cache_dir / "cdx" / f"{key}.json"
        if cache_f.exists():
            rows = json.loads(cache_f.read_text(encoding="utf-8"))
        else:
            params = {
                "url": url,
                "from": start.replace("-", ""),
                "to": end.replace("-", ""),
                "output": "json",
                "collapse": collapse,
                "limit": str(limit),
                "fl": "timestamp,original,statuscode,mimetype",
            }
            r = self._get(CDX_URL, params=params)
            rows = r.json() if (r.status_code == 200 and r.content[:1] == b"[") else []
            cache_f.write_text(json.dumps(rows), encoding="utf-8")

        snaps: list[Snapshot] = []
        for row in rows[1:] if rows else []:       # row 0 is the CDX header
            if len(row) < 4:
                continue
            s = Snapshot(timestamp=row[0], original=row[1],
                         statuscode=str(row[2]), mimetype=str(row[3]))
            if only_ok and s.statuscode not in ("200", "-"):
                continue
            snaps.append(s)
        return snaps

    # -- raw snapshot body ----------------------------------------------------

    def fetch_snapshot_raw(self, snap: Snapshot) -> bytes | None:
        """Fetch the ORIGINAL archived bytes via the ``id_`` modifier. Cached."""
        key = self._cache_key(f"{snap.timestamp}|{snap.original}")
        cache_f = self.cache_dir / "snap" / f"{key}.bin"
        if cache_f.exists():
            data = cache_f.read_bytes()
            return data or None
        raw_url = f"{WEB_URL}/{snap.timestamp}id_/{snap.original}"
        try:
            r = self._get(raw_url)
        except requests.RequestException:
            return None
        if r.status_code != 200:
            cache_f.write_bytes(b"")   # negative-cache so we don't retry a dead snap
            return None
        cache_f.write_bytes(r.content)
        return r.content

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _retry_wait(retry_after: str | None, attempt: int) -> float:
        if retry_after:
            try:
                return min(120.0, max(0.0, float(retry_after)))
            except ValueError:
                pass  # HTTP-date form (rare from archive.org) -> fall through
        return min(60.0, 2.0 ** attempt)

    @staticmethod
    def _cache_key(s: str) -> str:
        return hashlib.sha1(s.encode("utf-8")).hexdigest()[:20]


# module-level convenience wrappers (used by tests / quick scripts) ----------

def cdx_snapshots(url: str, start: str, end: str,
                  cache_dir: str | Path) -> list[Snapshot]:
    return Wayback(cache_dir).cdx_snapshots(url, start, end)


def fetch_snapshot_raw(snap: Snapshot, cache_dir: str | Path) -> bytes | None:
    return Wayback(cache_dir).fetch_snapshot_raw(snap)
