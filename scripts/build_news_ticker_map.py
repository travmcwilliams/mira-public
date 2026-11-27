"""(Re)build acquire/news/ticker_map.csv — the campaign's default ticker map.

Source: SEC company_tickers.json (public, keyless, ordered by market cap desc).
Takes the top --n tickers (deduped on share-class root, so BRK-B keeps its
Yahoo-compatible symbol) and appends the curated headline aliases from
news.entities._DEFAULT_ALIASES ("google", "facebook", "jp morgan", ...) that
official SEC names would never match.

    python scripts/build_news_ticker_map.py            # top 1000 (default)
    python scripts/build_news_ticker_map.py --n 2000

After regenerating: `python scripts/news_campaign.py retag` then `... export`
so existing articles pick up the new map (see acquire/news/README.md).
"""

from __future__ import annotations

import os
import argparse
import csv
import sys
from pathlib import Path

import requests

_ACQUIRE = Path(__file__).resolve().parents[1] / "acquire"
if str(_ACQUIRE) not in sys.path:
    sys.path.insert(0, str(_ACQUIRE))

from news.entities import _DEFAULT_ALIASES, load_ticker_map  # noqa: E402

SEC_URL = "https://www.sec.gov/files/company_tickers.json"
OUT = _ACQUIRE / "news" / "ticker_map.csv"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1000, help="top-N tickers by cap")
    ap.add_argument("--out", default=str(OUT))
    # SEC fair-access policy 403s requests without a contact in the User-Agent.
    ap.add_argument("--user-agent", default=os.environ.get("MIRA_SEC_USER_AGENT"),
                    help="SEC requires a descriptive User-Agent with YOUR contact info, "
                         "e.g. 'mira-research you@example.com' (or set MIRA_SEC_USER_AGENT)")
    a = ap.parse_args(argv)
    if not a.user_agent:
        ap.error("--user-agent (or MIRA_SEC_USER_AGENT) is required by SEC fair-access policy")

    r = requests.get(SEC_URL, headers={"User-Agent": a.user_agent}, timeout=60)
    r.raise_for_status()
    data = r.json()

    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for idx in sorted(data, key=int):       # file order = market cap descending
        e = data[idx]
        ticker, name = e["ticker"].strip().upper(), e["title"].strip()
        root = ticker.split("-")[0].split(".")[0]
        if root in seen or not name or len(name) < 4:
            continue
        seen.add(root)
        rows.append((ticker, name.title()))
        if len(rows) >= a.n:
            break

    extra = sum(1 for aliases in _DEFAULT_ALIASES.values()
                for al in aliases if len(al) >= 4)
    for ticker, aliases in _DEFAULT_ALIASES.items():
        rows.extend((ticker, al) for al in aliases if len(al) >= 4)

    out = Path(a.out)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ticker", "name"])
        w.writerows(rows)

    m = load_ticker_map(out)
    print(f"wrote {out}: {len(rows)} rows ({a.n} SEC + {extra} curated) -> "
          f"{len(m)} distinct tickers, {sum(len(v) for v in m.values())} aliases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
