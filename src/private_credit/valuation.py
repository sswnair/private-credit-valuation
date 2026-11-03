"""Fair value of one loan: the yield method while it performs and the
recovery method once it is impaired.

Yield method
    Each coupon still to come is projected at max(F + b, floor) + spread,
    where F is the curve's forward rate for the period and b the SOFR basis.
    Each cash flow is discounted period by period at the projected index plus
    the discount margin (DM):
        DF_k = DF_k-1 / (1 + (F_k + b + DM) * tau_k),   tau = actual/360
    On a payment date, with the floor out of play and DM equal to the spread,
    the loan is worth exactly par.

    The borrower may repay early at the call price and will when that is
    cheaper than keeping the loan. So the value is the lowest of: holding to
    maturity, repaying today if the loan allows it, and repaying on any later
    payment date at that date's call price (price to worst). On a repayment
    date the scheduled amortization is paid at par and the rest at the call
    price.

    Prices are clean, in percent of the principal outstanding. The floor is
    valued at its intrinsic value on the forward curve, which is close enough
    while SOFR is well above every floor, as it is here.

Calibration
    The price paid at entry is taken as fair value on that day. DM0 is the
    discount margin that reprices the loan to it.

Rolling the discount margin forward
    DM_t = DM0 + beta * [S(score0, t) - S(score0, entry)] + [S(score_t, t) - S(score0, t)]
    S(score, t) is the public high yield spread for a credit score on day t.
    The first bracket moves the discount margin with the market for a
    borrower of the entry credit quality, and beta sets how much of that
    move passes through. The second adds the gap between the borrower's
    credit quality now and at entry, at today's spreads.

Credit score
    Leverage (net debt / EBITDA) and interest coverage (EBITDA / interest)
    each map to a score where 0 is the BB index, 1 the single-B index and 2
    the CCC index:
        leverage   3.5x -> 0,  5.5x -> 1,  7.5x -> 2
        coverage   3.0x -> 0,  1.75x -> 1, 1.1x -> 2
    linear in between and capped at both ends. The score is the average of
    the two. Interest is net debt at the loan's own coupon, standing in for
    the borrower's cost of debt. S(score) is interpolated between the three
    index spreads in logs, since spreads widen roughly geometrically as
    ratings fall. The notch shown in the report is the score in thirds:
    BB, BB-, B+, B, B-, CCC+, CCC.

Recovery method
    Enterprise value = LTM EBITDA * ev_multiple * (1 - 5% sale costs)
    Coverage         = (enterprise value - debt ranking ahead) / facility outstanding
    A loan is impaired when coverage is below 1, that is when a sale of the
    business would not repay the facility in full. It goes on non-accrual and
    is valued at its recovery, 100 * coverage, discounted for one year at
    SOFR plus its discount margin.

Sources: ICE BofA BB, single-B and CCC & lower US High Yield Index
option-adjusted spreads, SOFR and 90-day average SOFR, all from FRED.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .curve import Curve, accrual, sofr_basis, treasury_curve
from .data import HIGH_YIELD, SOFR, SOFR_AVERAGE, SPREADS
from .loans import Loan

LEVERAGE_ANCHORS = (3.5, 5.5, 7.5)
COVERAGE_ANCHORS = (3.0, 1.75, 1.1)
SCORES = (0.0, 1.0, 2.0)
NOTCHES = ("BB", "BB-", "B+", "B", "B-", "CCC+", "CCC")
SALE_COSTS = 0.05
WORKOUT_YEARS = 1.0


@dataclasses.dataclass(frozen=True)
class Market:
    """The market inputs on one day, as decimals."""

    date: pd.Timestamp
    curve: Curve
    basis: float
    sofr: float
    sofr_average: float
    spreads: tuple[float, float, float]
    high_yield: float


def market_inputs(row: pd.Series, date=None) -> Market:
    """Market inputs from one row of FRED data in percent. With `date`, the
    row's levels are applied on that day instead of the row's own, which is
    how the bridge holds the market still while time moves on."""
    date = pd.Timestamp(date if date is not None else row.name)
    curve = treasury_curve(row, date)
    return Market(
        date=date,
        curve=curve,
        basis=sofr_basis(curve, row[SOFR]),
        sofr=row[SOFR] / 100,
        sofr_average=row[SOFR_AVERAGE] / 100,
        spreads=tuple(row[SPREADS[r]] / 100 for r in ("BB", "B", "CCC")),
        high_yield=row[HIGH_YIELD] / 100,
    )


# ---------------------------------------------------------------------------
# The yield method

@dataclasses.dataclass(frozen=True)
class Price:
    clean: float
    accrued: float
    to: str


def price(loan: Loan, mkt: Market, dm: float, outstanding: float = 1.0) -> Price:
    """Clean price to worst on mkt.date, percent of the principal outstanding."""
    v = mkt.date
    if outstanding <= 0:
        raise ValueError(f"{loan.loan_id} has no principal outstanding on {v:%Y-%m-%d}")
    periods = [(s, e) for s, e in loan.periods() if e > v]
    if not periods:
        raise ValueError(f"{loan.loan_id} has matured by {v:%Y-%m-%d}")
    left = outstanding
    first_start = periods[0][0]
    accrued = left * loan.coupon_rate(mkt.sofr_average) * accrual(first_start, v) if first_start < v else 0.0
    candidates = []
    now = loan.call_price(v)
    if now is not None:
        candidates.append((left * now / 100 + accrued, "call now"))
    df, pv = 1.0, 0.0
    for start, end in periods:
        from_day = max(start, v)
        forward = mkt.curve.forward(from_day, end) + mkt.basis
        if start < v:
            known, rest = (v - start).days, (end - v).days
            index = (mkt.sofr_average * known + forward * rest) / (known + rest)
        else:
            index = forward
        coupon = left * loan.coupon_rate(index) * accrual(start, end)
        principal = loan.scheduled_principal(end, left)
        df /= 1.0 + (forward + dm) * accrual(from_day, end)
        if end < loan.maturity:
            call = loan.call_price(end)
            if call is not None:
                exit_value = pv + (coupon + principal + (left - principal) * call / 100) * df
                candidates.append((exit_value, f"call {end:%Y-%m-%d}"))
        pv += (coupon + principal) * df
        left -= principal
    candidates.append((pv, "maturity"))
    dirty, to = min(candidates, key=lambda c: c[0])
    return Price(float(100 * (dirty - accrued) / outstanding), float(100 * accrued / outstanding), to)


def calibrate(loan: Loan, mkt: Market) -> float:
    """The discount margin at which the loan is worth its entry price on mkt.date."""
    def gap(dm: float) -> float:
        return price(loan, mkt, dm).clean - loan.entry_price

    low, high = -0.05, 2.0
    if gap(low) < 0:
        raise ValueError(f"{loan.loan_id}: an entry price of {loan.entry_price} is more than the loan can be worth, given its call price")
    if gap(high) > 0:
        raise ValueError(f"{loan.loan_id}: an entry price of {loan.entry_price} is too low to calibrate")
    return float(brentq(gap, low, high, xtol=1e-12, maxiter=200))


# ---------------------------------------------------------------------------
# Credit quality

def leverage(ebitda: float, net_debt: float) -> float:
    return net_debt / ebitda


def interest_coverage(loan: Loan, ebitda: float, net_debt: float, sofr_average: float) -> float:
    """EBITDA over a year's interest on net debt at the loan's coupon."""
    interest = net_debt * loan.coupon_rate(sofr_average)
    return math.inf if interest <= 0 else ebitda / interest


def credit_score(lev: float, coverage: float) -> float:
    lev_score = float(np.interp(lev, LEVERAGE_ANCHORS, SCORES))
    cov_score = float(np.interp(-min(coverage, 1e9), [-a for a in COVERAGE_ANCHORS], SCORES))
    return (lev_score + cov_score) / 2


def notch(score: float) -> str:
    return NOTCHES[int(min(max(math.floor(score * 3 + 0.5), 0), len(NOTCHES) - 1))]


def rating_spread(score: float, mkt: Market) -> float:
    """The public spread for a credit score, interpolated in logs between the
    BB, single-B and CCC index spreads."""
    return float(np.exp(np.interp(score, SCORES, np.log(mkt.spreads))))


def discount_margin(dm0: float, beta: float, score0: float, score: float, entry: Market, mkt: Market) -> float:
    market_move = rating_spread(score0, mkt) - rating_spread(score0, entry)
    credit_gap = rating_spread(score, mkt) - rating_spread(score0, mkt)
    return dm0 + beta * market_move + credit_gap


# ---------------------------------------------------------------------------
# The recovery method

def enterprise_value(loan: Loan, ebitda: float) -> float:
    return ebitda * loan.ev_multiple * (1 - SALE_COSTS)


def ev_coverage(loan: Loan, ebitda: float, outstanding: float) -> float:
    """How many times a sale of the business would repay the facility, after
    the debt that ranks ahead of it."""
    return (enterprise_value(loan, ebitda) - loan.senior_ahead) / (loan.facility * outstanding)


def recovery_price(loan: Loan, ebitda: float, outstanding: float) -> float:
    """Percent of par a sale today would repay, before discounting."""
    return 100 * min(max(ev_coverage(loan, ebitda, outstanding), 0.0), 1.0)


def impaired_price(recovery: float, sofr: float, dm: float) -> float:
    """The recovery discounted for the time a sale or restructuring takes."""
    return recovery * math.exp(-(sofr + dm) * WORKOUT_YEARS)
