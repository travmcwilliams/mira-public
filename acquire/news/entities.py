"""Map a headline to ticker(s) by company-name match.

Deliberately conservative: word-boundary matching over a curated alias map, so
"Apple unveils..." -> AAPL but "apple pie" won't (needs the company alias, and
common-word tickers are guarded). Load a bigger map from CSV (``ticker,name``) —
e.g. downstream tools's ``symbols`` table exported — via ``load_ticker_map``.

For a market-level series you don't need this at all; it's only for the optional
per-ticker breakdown.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

# Curated large-cap map — only names that actually surface in financial-news
# headlines. Aliases are lowercased, matched on word boundaries, and kept SPECIFIC
# (e.g. "target corp" not "target", "block inc" not "block") to avoid common-word
# false positives. Single-letter tickers (F/T/V/C) use full disambiguating names.
_DEFAULT_ALIASES: dict[str, list[str]] = {
    # mega-cap tech / internet
    "AAPL": ["apple inc", "apple"],
    "MSFT": ["microsoft"],
    "GOOGL": ["alphabet", "google"],
    "AMZN": ["amazon"],
    "META": ["meta platforms", "facebook", "instagram"],
    "NFLX": ["netflix"],
    "ORCL": ["oracle"],
    "CRM": ["salesforce"],
    "ADBE": ["adobe"],
    "IBM": ["international business machines"],
    "CSCO": ["cisco"],
    "PLTR": ["palantir"],
    "SNOW": ["snowflake"],
    "UBER": ["uber technologies", "uber"],
    "ABNB": ["airbnb"],
    "SHOP": ["shopify"],
    "SPOT": ["spotify"],
    "SNAP": ["snap inc"],
    "PINS": ["pinterest"],
    "RBLX": ["roblox"],
    "COIN": ["coinbase"],
    "HOOD": ["robinhood"],
    "PYPL": ["paypal"],
    "SQ": ["block inc"],
    "BABA": ["alibaba"],
    "PDD": ["pinduoduo"],
    "NIO": ["nio inc"],
    # semiconductors
    "NVDA": ["nvidia"],
    "AMD": ["advanced micro devices"],
    "INTC": ["intel"],
    "MU": ["micron"],
    "AVGO": ["broadcom"],
    "QCOM": ["qualcomm"],
    "TXN": ["texas instruments"],
    "TSM": ["taiwan semiconductor"],
    "ASML": ["asml"],
    "MRVL": ["marvell technology"],
    "ARM": ["arm holdings"],
    "SMCI": ["super micro"],
    "DELL": ["dell technologies"],
    # financials
    "JPM": ["jpmorgan", "jp morgan"],
    "GS": ["goldman sachs"],
    "BAC": ["bank of america"],
    "WFC": ["wells fargo"],
    "MS": ["morgan stanley"],
    "C": ["citigroup"],
    "BLK": ["blackrock"],
    "BRK": ["berkshire hathaway"],
    "AXP": ["american express"],
    "SCHW": ["charles schwab"],
    "V": ["visa inc"],
    "MA": ["mastercard"],
    "COF": ["capital one"],
    # healthcare / pharma
    "PFE": ["pfizer"],
    "JNJ": ["johnson & johnson", "johnson and johnson"],
    "MRK": ["merck"],
    "ABBV": ["abbvie"],
    "LLY": ["eli lilly"],
    "UNH": ["unitedhealth"],
    "CVS": ["cvs health"],
    "MRNA": ["moderna"],
    "AMGN": ["amgen"],
    "TMO": ["thermo fisher"],
    "BMY": ["bristol myers"],
    # energy
    "XOM": ["exxon", "exxonmobil"],
    "CVX": ["chevron"],
    "COP": ["conocophillips"],
    "SLB": ["schlumberger"],
    "OXY": ["occidental petroleum"],
    # consumer / retail
    "WMT": ["walmart"],
    "COST": ["costco"],
    "TGT": ["target corp", "target corporation"],
    "HD": ["home depot"],
    "LOW": ["lowe's"],
    "MCD": ["mcdonald's"],
    "SBUX": ["starbucks"],
    "NKE": ["nike"],
    "KO": ["coca-cola", "coca cola"],
    "PEP": ["pepsico", "pepsi"],
    "PG": ["procter & gamble"],
    "DIS": ["disney"],
    "CMCSA": ["comcast"],
    # autos / industrials
    "TSLA": ["tesla"],
    "F": ["ford motor"],
    "GM": ["general motors"],
    "RIVN": ["rivian"],
    "LCID": ["lucid motors", "lucid group"],
    "BA": ["boeing"],
    "CAT": ["caterpillar"],
    "GE": ["general electric"],
    "MMM": ["3m company"],
    "HON": ["honeywell"],
    "RTX": ["raytheon"],
    "LMT": ["lockheed martin"],
    "DE": ["john deere", "deere & company"],
    # telecom / media
    "T": ["at&t"],
    "VZ": ["verizon"],
    "TMUS": ["t-mobile"],
    "WBD": ["warner bros discovery", "warner bros"],
    # meme / travel
    "GME": ["gamestop"],
    "AMC": ["amc entertainment"],
    "DAL": ["delta air lines"],
    "UAL": ["united airlines"],
    "AAL": ["american airlines"],
}


class TickerMatcher:
    def __init__(self, aliases: dict[str, list[str]] | None = None) -> None:
        src = aliases or _DEFAULT_ALIASES
        # Build (compiled word-boundary regex, ticker) pairs, longest alias first
        # so "advanced micro devices" wins over a bare token.
        pairs: list[tuple[str, str]] = []
        for ticker, names in src.items():
            for name in names:
                pairs.append((name.lower().strip(), ticker))
        pairs.sort(key=lambda p: len(p[0]), reverse=True)
        self._patterns = [
            (re.compile(rf"(?<![\w]){re.escape(name)}(?![\w])"), ticker)
            for name, ticker in pairs
        ]

    def match(self, text: str) -> set[str]:
        low = (text or "").lower()
        return {ticker for pat, ticker in self._patterns if pat.search(low)}


def load_ticker_map(csv_path: str | Path) -> dict[str, list[str]]:
    """Load ``ticker,name`` rows into an alias map (name + a de-suffixed variant)."""
    out: dict[str, list[str]] = {}
    suffixes = re.compile(
        r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|"
        r"holdings|group|the|sa|nv|ag)\b\.?", re.IGNORECASE)
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ticker = (row.get("ticker") or "").strip().upper()
            name = (row.get("name") or "").strip()
            if not ticker or not name or len(name) < 4:
                continue
            variants = {name.lower()}
            short = suffixes.sub("", name).strip().lower()
            if len(short) >= 4:
                variants.add(short)
            out.setdefault(ticker, [])
            out[ticker].extend(v for v in variants if v not in out[ticker])
    return out
