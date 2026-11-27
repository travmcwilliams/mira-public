"""Generate the synthetic restaurant sample datasets in data/sample/.

Both files are fully synthetic (seeded RNG, invented names). They mirror the column
layout of a typical POS labor export and a daily sales/labor join, so the restaurant
features, dashboards and tests have data to run on without any real business's records.

    python scripts/make_synthetic_restaurant.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample"

FIRST = ["Alex", "Sam", "Jordan", "Taylor", "Casey", "Riley", "Morgan", "Jamie", "Avery",
         "Quinn", "Drew", "Reese", "Skyler", "Rowan", "Parker", "Emerson", "Hayden", "Logan",
         "Finley", "Sage"]
LAST = ["Rivera", "Chen", "Patel", "Okafor", "Nguyen", "Kowalski", "Haddad", "Silva",
        "Larsen", "Moreau", "Tanaka", "Fischer", "Novak", "Ibrahim", "Costa", "Murphy",
        "Schmidt", "Ortiz", "Dubois", "Kim", "Abara", "Bauer", "Castillo", "Dalton", "Eriksen",
        "Farah", "Gallo", "Horvat", "Iyer", "Jensen", "Keane", "Lindqvist", "Mendes", "Nakamura",
        "Oyelaran", "Petrov", "Quintero", "Rossi", "Sato", "Torres", "Ueda", "Varga", "Walsh",
        "Xu", "Yilmaz", "Zielinski", "Adeyemi", "Brennan", "Cardoso", "Demir", "Esposito",
        "Fontaine", "Grant", "Holm", "Ivanova", "Joshi"]
# role -> (count, hourly base pay, sells?, tipped?)
ROLES = {"Server": (18, 2.63, True, True), "Bartender": (10, 5.0, True, True),
         "Busser/Runner": (8, 8.0, False, True), "Host": (6, 12.0, False, False),
         "Dish/Porter": (7, 15.0, False, False), "Manager": (4, 28.0, False, False),
         "Training": (3, 10.0, False, False)}


def labor(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    # One unique invented person per slot (names are text/id-like, as in a real export),
    # plus a few people who also worked a second role in the period (multi-role rows).
    n_people = sum(n for n, *_ in ROLES.values())
    lasts = list(rng.permutation(LAST))[:n_people]
    people = [(str(rng.choice(FIRST)), str(last)) for last in lasts]
    slots = [role for role, (n, *_r) in ROLES.items() for _ in range(n)]
    second = {i: r for i, r in zip(rng.choice(len(slots), 8, replace=False),
                                   rng.choice(["Server", "Bartender", "Busser/Runner", "Host"], 8))}
    assert len(LAST) >= len(slots), "need one invented last name per person"
    assignments = [(people[i], role) for i, role in enumerate(slots)]
    assignments += [(people[i], r) for i, r in second.items() if r != slots[i]]
    # One fixed cross-trained person (three roles) for the role-mix tests.
    assignments += [(("Morgan", "Ashby"), r) for r in ("Server", "Bartender", "Host")]
    for (first, last), role in assignments:
        _n, pay, sells, tipped = ROLES[role]
        reg = float(rng.uniform(8, 520))
        ot = float(rng.choice([0.0, 0.0, 0.0, rng.uniform(1, 60)]))
        sales = float(reg * rng.uniform(90, 260)) if sells else 0.0
        credit = sales * rng.uniform(0.15, 0.21) if sells else 0.0
        cash = sales * rng.uniform(0.01, 0.04) if sells else 0.0
        tender = float(rng.uniform(0, 60)) if sells else 0.0
        total_tips = credit + cash + tender
        contrib = credit if sells else 0.0
        dist = total_tips * rng.uniform(0.55, 0.8) if tipped else 0.0
        rows.append({
            "Employee ID": np.nan,
            "Last Name": last, "First Name": first,
            "Role": role, "Reg Hrs": round(reg, 2), "1.5x Hrs": round(ot, 2),
            "PayPerHour": pay, "Total Pay": round(reg * pay + ot * pay * 1.5, 2),
            "Net Sales": round(sales, 2),
            "Non Revenue Receipts": round(float(rng.choice([0.0, 0.0, rng.uniform(-200, 1500)])), 2),
            "Auto Grat": 0.0, "Cash Tips": round(cash, 2), "Credit Tips": round(credit, 2),
            "Tender Tips": round(tender, 2), "Total Tips": round(total_tips, 2),
            "Declared Tips": 0.0, "Contributions": round(contrib, 2),
            "Distributions": round(dist, 2),
        })
    return pd.DataFrame(rows)


def daily(rng: np.random.Generator, days: int = 365) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    dow_mult = np.array([0.7, 0.75, 0.85, 1.0, 1.35, 1.5, 1.1])  # Mon..Sun
    rows = []
    for d in dates:
        base = 6500 * dow_mult[d.dayofweek] * (1 + 0.12 * np.sin(2 * np.pi * d.dayofyear / 365))
        net = float(base * rng.normal(1, 0.08))
        guests = int(net / rng.uniform(38, 46))
        checks = int(guests / rng.uniform(1.8, 2.4))
        reg_h = float(net / rng.uniform(55, 75))
        ot_h = float(max(0.0, rng.normal(4, 3)))
        wages = reg_h * 14.5 + ot_h * 21.75
        rows.append({
            "trading_day_date": d.date().isoformat(), "day_of_week": d.day_name(),
            "month": d.month, "week_start": (d - pd.Timedelta(days=d.dayofweek)).date().isoformat(),
            "net_sales": round(net, 2), "tax": round(net * 0.08, 2),
            "gross": round(net * 1.08, 2), "comps": round(float(rng.uniform(0, net * 0.03)), 2),
            "guests": guests, "checks": checks, "avg_check": round(net / max(checks, 1), 2),
            "labor_hours": round(reg_h + ot_h, 2), "regular_hours": round(reg_h, 2),
            "ot_hours": round(ot_h, 2), "wages": round(wages, 2),
            "tips": round(net * rng.uniform(0.17, 0.2), 2),
            "labor_pct": round(wages / net, 4),
            "sales_per_labor_hour": round(net / (reg_h + ot_h), 2),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20250101)
    labor(rng).to_csv(OUT / "restaurant_labor_synthetic.csv", index=False)
    daily(rng).to_csv(OUT / "restaurant_daily_synthetic.csv", index=False)
    print(f"wrote {OUT / 'restaurant_labor_synthetic.csv'}")
    print(f"wrote {OUT / 'restaurant_daily_synthetic.csv'}")


if __name__ == "__main__":
    main()
