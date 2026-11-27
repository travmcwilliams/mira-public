"""Keyless Federal Reserve FOMC scraper — statements + minutes from calendar pages.

Sources (public HTML, no API key):

  * Calendar hub: ``https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm``
    (covers recent years; historical year pages follow the same link shapes)
  * Statement HTML: ``/newsevents/pressreleases/monetaryYYYYMMDDa.htm``
  * Minutes HTML:   ``/monetarypolicy/fomcminutesYYYYMMDD.htm``

Network I/O lives behind a ``Transport`` callable (``url -> response text``),
same seam as ``macro.fred`` / ``events.fred_releases`` — unit tests inject
fixture HTML and never hit the wire.

Politeness: sequential GETs, small jitter between requests, exponential backoff
on 429/5xx when using the default transport. Injected transports skip sleep.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable, Sequence
from urllib.parse import urljoin

from bs4 import BeautifulSoup

# url -> response body (text). Swap in tests.
Transport = Callable[[str], str]

BASE = "https://www.federalreserve.gov"
CALENDAR_URL = f"{BASE}/monetarypolicy/fomccalendars.htm"
_UA = "mira-cb/0.1 (research; keyless FOMC calendar scrape)"

BANK = "fed"

# Main policy statement (not implementation note a1, not longer-run goals b/c).
_STATEMENT_HREF = re.compile(
    r"/newsevents/pressreleases/monetary(\d{8})a\.htm", re.IGNORECASE
)
_MINUTES_HREF = re.compile(
    r"/monetarypolicy/fomcminutes(\d{8})\.htm", re.IGNORECASE
)
_PRESS_CONF_HREF = re.compile(
    r"/monetarypolicy/fomcpres+conf(\d{8})\.htm", re.IGNORECASE
)
_RELEASED_RE = re.compile(
    r"Released\s+"
    r"(January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+(\d{1,2}),\s*(20\d{2})",
    re.IGNORECASE,
)
_MONTHS = {
    m.lower(): i
    for i, m in enumerate(
        [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ],
        start=1,
    )
}


@dataclass(frozen=True)
class CalendarLink:
    """One document pointer scraped from a calendar page."""

    doc_type: str          # statement | minutes | press_conf
    url: str               # absolute
    meeting_date: str      # ISO from URL YYYYMMDD → decision/meeting end date
    published_at: str      # best-effort ISO datetime for release
    bank: str = BANK


@dataclass(frozen=True)
class ScrapedDoc:
    """Store-ready document (pre-insert)."""

    bank: str
    doc_type: str
    published_at: str
    url: str
    raw_text: str


# --------------------------------------------------------------------------- #
# transport seam + polite default
# --------------------------------------------------------------------------- #

class _PoliteSession:
    """Sequential requests with jitter + exponential backoff on soft failures."""

    def __init__(
        self,
        *,
        min_delay_s: float = 0.75,
        max_delay_s: float = 1.75,
        max_retries: int = 4,
        timeout: float = 45.0,
    ) -> None:
        self.min_delay_s = min_delay_s
        self.max_delay_s = max_delay_s
        self.max_retries = max_retries
        self.timeout = timeout
        self._last = 0.0

    def _throttle(self) -> None:
        if self._last <= 0:
            self._last = time.monotonic()
            return
        wait = random.uniform(self.min_delay_s, self.max_delay_s)
        elapsed = time.monotonic() - self._last
        if elapsed < wait:
            time.sleep(wait - elapsed)
        self._last = time.monotonic()

    def get(self, url: str) -> str:
        import requests

        delay = 1.0
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = requests.get(
                    url,
                    timeout=self.timeout,
                    headers={
                        "User-Agent": _UA,
                        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                    },
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    ra = resp.headers.get("Retry-After")
                    sleep_s = float(ra) if ra and ra.isdigit() else delay
                    time.sleep(sleep_s)
                    delay = min(delay * 2, 60.0)
                    last_err = RuntimeError(
                        f"HTTP {resp.status_code} for {url}"
                    )
                    continue
                resp.raise_for_status()
                self._last = time.monotonic()
                return resp.text
            except requests.RequestException as exc:
                last_err = exc
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        raise RuntimeError(f"fetch failed after {self.max_retries} tries: {url}") from last_err


_DEFAULT_SESSION: _PoliteSession | None = None


def default_transport(url: str) -> str:
    """Live polite GET — the only place requests talks to federalreserve.gov."""
    global _DEFAULT_SESSION
    if _DEFAULT_SESSION is None:
        _DEFAULT_SESSION = _PoliteSession()
    return _DEFAULT_SESSION.get(url)


# --------------------------------------------------------------------------- #
# calendar parsing
# --------------------------------------------------------------------------- #

def _ymd_to_iso(ymd: str) -> str:
    """YYYYMMDD → YYYY-MM-DD."""
    return f"{ymd[0:4]}-{ymd[4:6]}-{ymd[6:8]}"


def _ymd_to_published(ymd: str, *, hour: int = 14, minute: int = 0) -> str:
    """Statement release convention: meeting-end date at 14:00 ET ≈ 19:00 UTC.

    We store a naive ISO local-board convention of ``YYYY-MM-DD 14:00:00``
    (Fed statement release clock time on the decision day) — same date-precision
    honesty as the FRED calendar adapter's midnight placeholder, but with the
    well-known 2pm ET FOMC stamp for joinability.
    """
    return f"{_ymd_to_iso(ymd)} {hour:02d}:{minute:02d}:00"


def _parse_released_nearby(html_fragment: str, fallback_ymd: str) -> str:
    """Prefer explicit 'Released Month D, YYYY' near a minutes link."""
    m = _RELEASED_RE.search(html_fragment or "")
    if not m:
        return _ymd_to_published(fallback_ymd)
    mon, day, year = m.group(1), int(m.group(2)), int(m.group(3))
    month = _MONTHS[mon.lower()]
    return f"{year:04d}-{month:02d}-{day:02d} 14:00:00"


def parse_calendar_links(html: str, *, base: str = BASE) -> list[CalendarLink]:
    """Extract statement / minutes / press_conf HTML links from a calendar page.

    Dedupes by absolute URL. Statement links keep only the main ``…a.htm``
    policy statement (not ``a1`` implementation notes or ``b``/``c`` companions).
    """
    soup = BeautifulSoup(html or "", "html.parser")
    found: dict[str, CalendarLink] = {}

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        # Normalize relative paths.
        if href.startswith("//"):
            abs_url = "https:" + href
        elif href.startswith("http"):
            abs_url = href
        else:
            abs_url = urljoin(base + "/", href.lstrip("/"))

        path = abs_url.replace(base, "")
        # Statement
        m = _STATEMENT_HREF.search(path) or _STATEMENT_HREF.search(href)
        if m:
            ymd = m.group(1)
            link = CalendarLink(
                doc_type="statement",
                url=abs_url.split("?")[0],
                meeting_date=_ymd_to_iso(ymd),
                published_at=_ymd_to_published(ymd),
            )
            found[link.url] = link
            continue

        m = _MINUTES_HREF.search(path) or _MINUTES_HREF.search(href)
        if m:
            ymd = m.group(1)
            # Walk parent text for "Released …" when present.
            parent_txt = ""
            parent = a.parent
            for _ in range(4):
                if parent is None:
                    break
                parent_txt = parent.get_text(" ", strip=True)
                if "Released" in parent_txt:
                    break
                parent = parent.parent
            link = CalendarLink(
                doc_type="minutes",
                url=abs_url.split("?")[0],
                meeting_date=_ymd_to_iso(ymd),
                published_at=_parse_released_nearby(parent_txt, ymd),
            )
            found[link.url] = link
            continue

        m = _PRESS_CONF_HREF.search(path) or _PRESS_CONF_HREF.search(href)
        if m:
            ymd = m.group(1)
            link = CalendarLink(
                doc_type="press_conf",
                url=abs_url.split("?")[0],
                meeting_date=_ymd_to_iso(ymd),
                published_at=_ymd_to_published(ymd),
            )
            found[link.url] = link

    # Stable order: by meeting_date then doc_type.
    return sorted(
        found.values(),
        key=lambda c: (c.meeting_date, c.doc_type, c.url),
    )


def extract_document_text(html: str) -> str:
    """Pull readable body text from a Fed statement/minutes HTML page.

    Prefers ``#article`` / ``#content`` / ``main`` containers; strips nav/script.
    """
    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()

    root = None
    for sel in ("#article", "#content", "main", "article", ".col-xs-12"):
        if sel.startswith(".") or sel.startswith("#"):
            root = soup.select_one(sel)
        else:
            root = soup.find(sel)
        if root is not None:
            break
    if root is None:
        root = soup.body or soup

    text = root.get_text("\n", strip=True)
    # Drop common chrome crumbs.
    lines = []
    skip_prefixes = (
        "skip to main",
        "an official website",
        "board of governors",
        "stay connected",
        "last update:",
    )
    for line in text.splitlines():
        low = line.strip().lower()
        if not low:
            lines.append("")
            continue
        if any(low.startswith(p) for p in skip_prefixes):
            continue
        lines.append(line.strip())
    # Collapse excessive blank lines.
    out: list[str] = []
    blank = 0
    for ln in lines:
        if not ln:
            blank += 1
            if blank <= 1:
                out.append("")
            continue
        blank = 0
        out.append(ln)
    return "\n".join(out).strip()


# --------------------------------------------------------------------------- #
# fetch pipeline
# --------------------------------------------------------------------------- #

def fetch_calendar_links(
    *,
    transport: Transport | None = None,
    calendar_urls: Sequence[str] | None = None,
) -> list[CalendarLink]:
    """Fetch calendar page(s) and return de-duplicated document links."""
    get = transport or default_transport
    urls = list(calendar_urls) if calendar_urls else [CALENDAR_URL]
    all_links: dict[str, CalendarLink] = {}
    for u in urls:
        html = get(u)
        for link in parse_calendar_links(html):
            all_links[link.url] = link
    return sorted(
        all_links.values(),
        key=lambda c: (c.meeting_date, c.doc_type, c.url),
    )


def fetch_document(
    link: CalendarLink,
    *,
    transport: Transport | None = None,
) -> ScrapedDoc:
    """Fetch one document page and extract raw text."""
    get = transport or default_transport
    html = get(link.url)
    text = extract_document_text(html)
    if not text:
        raise ValueError(f"empty document body for {link.url}")
    return ScrapedDoc(
        bank=link.bank,
        doc_type=link.doc_type,
        published_at=link.published_at,
        url=link.url,
        raw_text=text,
    )


def scrape_fomc(
    *,
    transport: Transport | None = None,
    calendar_urls: Sequence[str] | None = None,
    doc_types: Iterable[str] = ("statement", "minutes"),
    start: str | None = None,
    end: str | None = None,
    max_docs: int | None = None,
) -> list[dict]:
    """End-to-end offline-testable scrape → store-ready row dicts.

    ``start``/``end`` filter on ``meeting_date`` (ISO). ``max_docs`` caps how
    many document bodies are fetched (calendar parse still sees the full page).
    """
    wanted = {d.lower() for d in doc_types}
    links = [
        ln
        for ln in fetch_calendar_links(
            transport=transport, calendar_urls=calendar_urls
        )
        if ln.doc_type in wanted
    ]
    if start:
        links = [ln for ln in links if ln.meeting_date >= start[:10]]
    if end:
        links = [ln for ln in links if ln.meeting_date <= end[:10]]
    if max_docs is not None:
        links = links[: int(max_docs)]

    rows: list[dict] = []
    for ln in links:
        doc = fetch_document(ln, transport=transport)
        rows.append(
            {
                "bank": doc.bank,
                "doc_type": doc.doc_type,
                "published_at": doc.published_at,
                "url": doc.url,
                "raw_text": doc.raw_text,
            }
        )
    return rows


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
