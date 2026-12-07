"""Made-up market data and schedules for the tests, so they run without a
download. The numbers are for testing only: the real schedules are in
data/bxsl and the real market data comes from FRED."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from private_credit.data import MARKET_COLUMNS
from private_credit.sec import COLUMNS


def flat_row(date="2024-03-31", rate=4.0, bb=2.0, b=3.0, ccc=8.0, hy=3.2, sofr=None, sofr_average=None) -> pd.Series:
    """One day of market data: every Treasury yield at `rate`, SOFR at
    `sofr` (default `rate`) and the index spreads as given, all in percent."""
    row = pd.Series({c: float(rate) for c in MARKET_COLUMNS}, name=pd.Timestamp(date))
    row["SOFR"] = rate if sofr is None else sofr
    row["SOFR90DAYAVG"] = row["SOFR"] if sofr_average is None else sofr_average
    row["BAMLH0A1HYBB"], row["BAMLH0A2HYB"], row["BAMLH0A3HYC"], row["BAMLH0A0HYM2"] = bb, b, ccc, hy
    return row


def flat_market(start="2023-10-02", end="2026-10-23", **levels) -> pd.DataFrame:
    """The same levels on every business day."""
    days = pd.bdate_range(start, end)
    row = flat_row(start, **levels)
    frame = pd.DataFrame([row.to_numpy()] * len(days), index=days, columns=row.index)
    frame.index.name = "date"
    return frame


def path(points: dict[str, float], days: pd.DatetimeIndex) -> np.ndarray:
    known = pd.Series(points, dtype=float)
    known.index = pd.to_datetime(known.index)
    return known.reindex(days.union(known.index)).interpolate(method="index").ffill().bfill().reindex(days).to_numpy()


def moving_market(start="2023-10-02", end="2026-10-23") -> pd.DataFrame:
    """Rates that fall in steps from late 2024, and spreads that jump in
    early April 2025 and are back by the end of May."""
    days = pd.bdate_range(start, end)
    steps = [("2023-01-01", 5.31), ("2024-09-19", 4.83), ("2024-11-08", 4.58), ("2024-12-19", 4.33),
             ("2025-09-18", 4.08), ("2025-10-30", 3.83), ("2025-12-11", 3.58)]
    calendar = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=120), pd.Timestamp(end) + pd.Timedelta(days=400))
    sofr = pd.Series(np.nan, index=calendar)
    for date, level in steps:
        sofr[sofr.index >= pd.Timestamp(date)] = level
    sofr = sofr.ffill().bfill()
    average = sofr.rolling(90).mean()
    ahead = {n: sofr[::-1].rolling(n).mean()[::-1] for n in (30, 91, 182, 365)}
    frame = pd.DataFrame(index=days)
    frame["SOFR"] = sofr.reindex(days).to_numpy()
    frame["SOFR90DAYAVG"] = average.reindex(days).to_numpy()
    frame["DGS1MO"] = ahead[30].reindex(days).to_numpy() - 0.03
    frame["DGS3MO"] = ahead[91].reindex(days).to_numpy() - 0.05
    frame["DGS6MO"] = ahead[182].reindex(days).to_numpy() - 0.05
    frame["DGS1"] = ahead[365].reindex(days).to_numpy() - 0.05
    two = path({"2023-10-02": 5.0, "2024-06-28": 4.7, "2024-09-30": 3.6, "2025-01-10": 4.3, "2025-06-30": 3.8, "2026-10-23": 3.5}, days)
    frame["DGS2"], frame["DGS3"], frame["DGS5"], frame["DGS7"] = two, two + 0.05, two + 0.15, two + 0.3
    shock = path({"2023-10-02": 0, "2025-04-01": 0, "2025-04-08": 1, "2025-05-30": 0, "2026-10-23": 0}, days)
    drift = path({"2023-10-02": 0, "2026-10-23": 1}, days)
    frame["BAMLH0A1HYBB"] = 2.2 - 0.3 * drift + 1.1 * shock
    frame["BAMLH0A2HYB"] = 3.6 - 0.5 * drift + 1.6 * shock
    frame["BAMLH0A3HYC"] = 9.5 - 1.0 * drift + 3.5 * shock
    frame["BAMLH0A0HYM2"] = 3.7 - 0.6 * drift + 1.4 * shock
    frame.index.name = "date"
    return frame[MARKET_COLUMNS]


def schedule(date, loans: list[dict]) -> pd.DataFrame:
    """A schedule of investments in the shape sec.read_schedule gives, from
    loans described by issuer, spread, floor, maturity, par and price, with
    non_accrual, section, reference and currency optional."""
    date = pd.Timestamp(date)
    rows = []
    for i, loan in enumerate(loans):
        price = loan.get("price", 100.0)
        rows.append({
            "date": date,
            "position": f"{loan['issuer']} {i + 1}",
            "issuer": loan["issuer"],
            "section": loan.get("section", "First Lien Debt"),
            "control": "non-controlled/non-affiliated",
            "industry": loan.get("industry", "Software"),
            "footnotes": "4 10",
            "reference": loan.get("reference", "SOFR"),
            "currency": loan.get("currency", "USD"),
            "spread": loan["spread"],
            "rate": np.nan,
            "pik_rate": loan.get("pik_rate", 0.0),
            "floor": loan.get("floor", 0.0075),
            "acquired": pd.Timestamp("2024-01-15"),
            "maturity": pd.Timestamp(loan["maturity"]),
            "par": loan["par"],
            "shares": np.nan,
            "cost": loan["par"],
            "fair_value": loan["par"] * price / 100,
            "net_assets_share": np.nan,
            "non_accrual": loan.get("non_accrual", False),
            "unfunded": False,
            "last_out": False,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


LOANS = [
    {"issuer": "Alpha Software, Inc.", "spread": 0.0500, "maturity": "2029-06-30", "par": 100e6, "price": 99.0},
    {"issuer": "Beta Health, LLC", "spread": 0.0575, "maturity": "2030-03-15", "par": 60e6, "price": 96.5},
    {"issuer": "Gamma Logistics Corp.", "spread": 0.0450, "maturity": "2028-11-20", "par": 40e6, "price": 100.25},
    {"issuer": "Delta Services, Inc.", "spread": 0.0650, "maturity": "2027-08-31", "par": 25e6, "price": 88.0},
]


def fund_table(dates) -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(list(dates)),
        "net_assets": 5e9, "nav_per_share": 25.0, "fair_value": 1e10,
        "l3_yield_min": 0.07, "l3_yield_max": 0.2, "l3_yield_average": 0.1,
    })


@pytest.fixture
def market() -> pd.DataFrame:
    return moving_market()
