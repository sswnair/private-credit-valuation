"""The loan terms and the payments they produce.

Conventions
    amounts       fractions of the original principal; multiply by the hold
                  for dollars
    payments      quarterly on calendar quarter ends, and at maturity
    interest      actual/360 on the principal outstanding in the period, at
                  max(index, floor) + spread
    index         a coupon already paid uses the 90-day average SOFR published
                  on its payment date, which stands in for SOFR compounded in
                  arrears over the quarter
    amortization  amort_pct of the original principal a year, paid in equal
                  parts on each quarter end before maturity; the rest is due
                  at maturity
    calls         call_schedule is a list of "date:price" steps separated by
                  semicolons. From each date the borrower may repay at that
                  price; before the first date it may not repay at all. An
                  empty schedule means it may repay at par at any time.
    non-accrual   a payment due while the loan is impaired is not made: the
                  interest is lost and the principal stays outstanding
"""

from __future__ import annotations

import dataclasses
from typing import Callable

import numpy as np
import pandas as pd

from .curve import accrual


def parse_calls(text) -> tuple[tuple[pd.Timestamp, float], ...]:
    """Turns "2025-03-15:102;2026-03-15:101" into ((2025-03-15, 102.0), (2026-03-15, 101.0))."""
    if text is None or (isinstance(text, float) and np.isnan(text)) or not str(text).strip():
        return ()
    steps = []
    for part in str(text).split(";"):
        date, _, price = part.strip().partition(":")
        if not price:
            raise ValueError(f"call step {part!r} is not date:price")
        steps.append((pd.Timestamp(date), float(price)))
    steps.sort()
    return tuple(steps)


@dataclasses.dataclass(frozen=True)
class Loan:
    """One loan. Amounts are in millions of US dollars, rates are decimals
    and prices are percent of par."""

    loan_id: str
    borrower: str
    sector: str
    facility: float
    hold: float
    senior_ahead: float
    entry_date: pd.Timestamp
    entry_price: float
    spread: float
    floor: float
    maturity: pd.Timestamp
    amort: float
    calls: tuple[tuple[pd.Timestamp, float], ...]
    ev_multiple: float
    repaid_on: pd.Timestamp | None = None
    repaid_price: float | None = None

    @classmethod
    def from_row(cls, row) -> "Loan":
        repaid = row["repaid_on"]
        repaid = None if pd.isna(repaid) else pd.Timestamp(repaid)
        return cls(
            loan_id=str(row["loan_id"]),
            borrower=str(row["borrower"]),
            sector=str(row["sector"]),
            facility=float(row["facility"]),
            hold=float(row["hold"]),
            senior_ahead=float(row["senior_ahead"]),
            entry_date=pd.Timestamp(row["entry_date"]),
            entry_price=float(row["entry_price"]),
            spread=float(row["spread_bp"]) / 10_000,
            floor=float(row["floor_pct"]) / 100,
            maturity=pd.Timestamp(row["maturity"]),
            amort=float(row["amort_pct"]) / 100,
            calls=parse_calls(row["call_schedule"]),
            ev_multiple=float(row["ev_multiple"]),
            repaid_on=repaid,
            repaid_price=None if repaid is None else float(row["repaid_price"]),
        )

    def call_price(self, date) -> float | None:
        """The price the borrower may repay at on a date, or None if it may not."""
        date = pd.Timestamp(date)
        if not self.calls:
            return 100.0
        price = None
        for start, step_price in self.calls:
            if start <= date:
                price = step_price
        return price

    def coupon_rate(self, index: float) -> float:
        return max(index, self.floor) + self.spread

    def payment_dates(self) -> list[pd.Timestamp]:
        """Quarter ends after the entry date and before maturity, then maturity."""
        dates = list(pd.date_range(self.entry_date + pd.Timedelta(days=1), self.maturity, freq="QE"))
        if not dates or dates[-1] != self.maturity:
            dates.append(self.maturity)
        return dates

    def periods(self) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """(start, end) of every interest period."""
        ends = self.payment_dates()
        starts = [self.entry_date, *ends[:-1]]
        return list(zip(starts, ends))

    def scheduled_principal(self, date, outstanding: float) -> float:
        """The principal due on a payment date: the quarterly amortization,
        or everything left at maturity."""
        if pd.Timestamp(date) >= self.maturity:
            return outstanding
        return min(self.amort / 4.0, outstanding)


@dataclasses.dataclass(frozen=True)
class Payment:
    """One payment, as fractions of the original principal."""

    date: pd.Timestamp
    interest: float
    principal: float
    outstanding: float
    index: float
    missed: bool = False
    repaid: bool = False


def rate_on(series: pd.Series, date) -> float:
    """The last value of a daily series on or before a date."""
    known = series.loc[: pd.Timestamp(date)].dropna()
    if known.empty:
        raise ValueError(f"no {series.name} on or before {pd.Timestamp(date):%Y-%m-%d}")
    return float(known.iloc[-1])


def payments(loan: Loan, sofr_average: pd.Series, impaired: Callable[[pd.Timestamp, float], bool], until) -> list[Payment]:
    """Every payment from entry up to and including `until`.

    sofr_average is the daily 90-day average SOFR in percent. impaired(date,
    outstanding) says whether the loan is impaired on a payment date; if it
    is, the payment is missed.
    """
    until = pd.Timestamp(until)
    outstanding = 1.0
    start = loan.entry_date
    made = []
    for date in loan.payment_dates():
        if date > until or (loan.repaid_on is not None and loan.repaid_on <= date):
            break
        index = rate_on(sofr_average, date) / 100
        if impaired(date, outstanding):
            made.append(Payment(date, 0.0, 0.0, outstanding, index, missed=True))
        else:
            interest = outstanding * loan.coupon_rate(index) * accrual(start, date)
            principal = loan.scheduled_principal(date, outstanding)
            outstanding -= principal
            made.append(Payment(date, interest, principal, outstanding, index))
        start = date
        if outstanding <= 1e-12:
            return made
    repaid = loan.repaid_on
    if repaid is not None and start < repaid <= until:
        index = rate_on(sofr_average, repaid) / 100
        interest = outstanding * loan.coupon_rate(index) * accrual(start, repaid)
        made.append(Payment(repaid, interest, outstanding * loan.repaid_price / 100, 0.0, index, repaid=True))
    return made


def outstanding_on(made: list[Payment], date) -> float:
    """Principal outstanding after every payment on or before a date."""
    left = 1.0
    for payment in made:
        if payment.date <= pd.Timestamp(date):
            left = payment.outstanding
    return left


def period_start(loan: Loan, date) -> pd.Timestamp:
    """The start of the interest period that a date falls in: the last
    payment date on or before it, or the entry date."""
    date = pd.Timestamp(date)
    start = loan.entry_date
    for paid_on in loan.payment_dates():
        if paid_on <= date:
            start = paid_on
    return start
