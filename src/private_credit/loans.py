"""BXSL's first lien loans: picked out of the schedule of investments and
merged into one row per loan.

Which positions count
    first lien debt on SOFR in US dollars, with par and fair value above
    zero and a maturity after the schedule date. Loans in euros, sterling or
    Canadian dollars, and the few at a fixed rate, are left out.

One loan, many positions
    BXSL lists add-on tranches and delayed draw pieces of the same loan as
    separate positions, each with its own acquisition date. Positions with
    the same issuer, maturity, spread and floor are one loan here: their par,
    cost and fair value are added up, so the loan's price is par-weighted.
    The same key matches a loan from one quarter end to the next. A loan
    whose spread or maturity was amended gets a new key, and drops out of
    that quarter's comparison.

Unfunded commitments
    Fair value includes the value of any undrawn part of a position, which
    is slightly negative when BXSL carries it below par, while par counts
    only what is drawn. A partly drawn position can look a few cents cheaper
    than it is. The schedule does not split the two, so the price is left
    as filed.

Payments
    The schedule does not give payment dates, amortization or call
    protection. Every loan here pays interest at the end of each calendar
    quarter and all its principal at maturity, at max(SOFR, floor) + spread,
    actual/360. Payment-in-kind interest is treated as if paid in cash.
"""

from __future__ import annotations

import dataclasses

import pandas as pd


@dataclasses.dataclass(frozen=True)
class Loan:
    """One loan's terms. Rates are decimals."""

    loan_id: str
    issuer: str
    industry: str
    spread: float
    floor: float
    maturity: pd.Timestamp

    def coupon_rate(self, index: float) -> float:
        return max(index, self.floor) + self.spread

    def periods(self, as_of) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """(start, end) of every interest period still running or to come
        on as_of: the current one starts on the last quarter end on or
        before as_of; each later one ends on a quarter end, and the last on
        the maturity date."""
        as_of = pd.Timestamp(as_of)
        if self.maturity <= as_of:
            return []
        ends = [d for d in pd.date_range(as_of + pd.Timedelta(days=1), self.maturity, freq="QE") if d < self.maturity]
        ends.append(self.maturity)
        start = as_of if as_of.is_quarter_end else as_of - pd.offsets.QuarterEnd(1)
        starts = [start.normalize(), *ends[:-1]]
        return list(zip(starts, ends))


def loan_id(issuer: str, maturity, spread: float, floor: float) -> str:
    return f"{issuer} | {pd.Timestamp(maturity):%Y-%m-%d} | S+{spread * 10_000:.0f} | floor {floor * 100:.2f}"


def first_lien(schedule: pd.DataFrame) -> pd.DataFrame:
    """The first lien SOFR positions in US dollars that can be valued: par
    and fair value above zero, maturing after the schedule date."""
    s = schedule
    keep = (
        (s["section"] == "First Lien Debt") & (s["reference"] == "SOFR") & (s["currency"] == "USD")
        & (s["par"] > 0) & (s["fair_value"] > 0) & (s["maturity"] > s["date"])
        & s["spread"].notna() & s["floor"].notna()
    )
    return s[keep]


def merge_positions(positions: pd.DataFrame) -> pd.DataFrame:
    """One row per loan: par, cost and fair value added up, price in percent
    of par, and the loan on non-accrual if any of its positions is."""
    if positions.empty:
        return pd.DataFrame(columns=["loan_id", "date", "issuer", "industry", "spread", "floor", "maturity", "par",
                                     "cost", "fair_value", "price", "non_accrual", "pik", "positions"])
    p = positions.assign(loan_id=[loan_id(i, m, s, f) for i, m, s, f in
                                  zip(positions["issuer"], positions["maturity"], positions["spread"], positions["floor"])])
    loans = p.groupby("loan_id", sort=True).agg(
        date=("date", "first"),
        issuer=("issuer", "first"),
        industry=("industry", "first"),
        spread=("spread", "first"),
        floor=("floor", "first"),
        maturity=("maturity", "first"),
        par=("par", "sum"),
        cost=("cost", "sum"),
        fair_value=("fair_value", "sum"),
        non_accrual=("non_accrual", "any"),
        pik=("pik_rate", lambda x: bool((x > 0).any())),
        positions=("position", "count"),
    ).reset_index()
    loans["price"] = 100.0 * loans["fair_value"] / loans["par"]
    return loans


def book(schedule: pd.DataFrame) -> pd.DataFrame:
    """The schedule's first lien SOFR loans, one row each."""
    return merge_positions(first_lien(schedule))


def to_loan(row) -> Loan:
    return Loan(
        loan_id=str(row["loan_id"]),
        issuer=str(row["issuer"]),
        industry=str(row["industry"]),
        spread=float(row["spread"]),
        floor=float(row["floor"]),
        maturity=pd.Timestamp(row["maturity"]),
    )
