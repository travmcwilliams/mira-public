"""Parse RSS 2.0 / Atom feed XML into dated headlines. Stdlib only.

Robust to the messiness of archived feeds: unknown namespaces, missing dates,
CDATA titles, and both ``<item>`` (RSS) and ``<entry>`` (Atom) shapes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree as ET


@dataclass(frozen=True)
class Headline:
    title: str
    published: datetime | None      # tz-aware UTC, or None if the feed omitted it
    link: str
    outlet: str

    @property
    def date(self) -> str | None:
        return self.published.date().isoformat() if self.published else None


def _localname(tag: str) -> str:
    """Strip the ``{namespace}`` prefix ElementTree prepends."""
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return (el.text or "").strip()


def _parse_date(raw: str) -> datetime | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    # RFC-822 (RSS pubDate): "Tue, 15 Jun 2021 13:04:00 GMT"
    try:
        dt = parsedate_to_datetime(raw)
        if dt is not None:
            return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError, IndexError):
        pass
    # ISO-8601 (Atom): "2021-06-15T13:04:00Z"
    iso = raw.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    # Bare date "2021-06-15"
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", raw)
    if m:
        return datetime(int(m[1]), int(m[2]), int(m[3]), tzinfo=timezone.utc)
    return None


def _child(el: ET.Element, *names: str) -> ET.Element | None:
    """First child whose localname is one of ``names``."""
    wanted = {n.lower() for n in names}
    for c in el:
        if _localname(c.tag) in wanted:
            return c
    return None


def _atom_link(el: ET.Element) -> str:
    """Atom <link href=...>; prefer rel=alternate, else the first link."""
    best = ""
    for c in el:
        if _localname(c.tag) != "link":
            continue
        href = c.get("href", "")
        if c.get("rel", "alternate") == "alternate" and href:
            return href
        best = best or href
    return best


def parse_feed(xml_bytes: bytes | str, outlet: str) -> list[Headline]:
    """Parse feed bytes into Headlines. Returns [] on unparseable input."""
    if isinstance(xml_bytes, bytes):
        # tolerate a stray BOM / leading whitespace
        xml_bytes = xml_bytes.lstrip()
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    # Find item/entry nodes anywhere in the tree (channel wrapper varies).
    out: list[Headline] = []
    for el in root.iter():
        ln = _localname(el.tag)
        if ln not in ("item", "entry"):
            continue
        title = _text(_child(el, "title"))
        if not title:
            continue
        date_el = _child(el, "pubdate", "published", "updated", "date")
        published = _parse_date(_text(date_el))
        link_el = _child(el, "link")
        if link_el is not None and _text(link_el):
            link = _text(link_el)                 # RSS <link>text</link>
        else:
            link = _atom_link(el)                 # Atom <link href=.../>
        out.append(Headline(title=title, published=published, link=link, outlet=outlet))
    return out
