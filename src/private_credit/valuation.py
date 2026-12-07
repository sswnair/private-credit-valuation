"""The yield method: a loan's price from its projected cash flows, the
discount margin that matches a mark, and the move of that margin with the
market.

Projected cash flows
    Each coupon still to come is max(F + b, floor) + spread, actual/360,
    where F is the curve's forward rate for the period and b the SOFR basis
    (see curve.py). In the period running on the valuation date, the part
    already past uses the 90-day average SOFR, which stands in for SOFR
    compounded in arrears. Principal comes back at maturity.

Discounting
    Each cash flow is discounted period by period at the projected index
    plus the discount margin (DM):
        DF_k = DF_k-1 / (1 + (F_k + b + DM) * tau_k),   tau = actual/360
    from the valuation date. With DM equal to the spread and the floor out
    of play, a loan is worth par on a payment date.

    Prices are clean, in percent of par: the accrued interest of the
    current period is taken off, as BXSL reports fair value without it.

Calibration
    DM0 is the discount margin at which the model price equals BXSL's mark
    (fair value / par) on the schedule date. Prices fall as the DM rises,
    so DM0 is found by bisection.

Rolling forward
    DM_t = DM0 + beta * (S_t - S_0)
    S is the option-adjusted spread of an ICE BofA US high yield index (the
    single-B index unless another is chosen) and beta the share of its
    moves that passes into the loan. Base rates move with the curve.

Yield
    The single discount rate y that gives the same price as the projected
    cash flows: DF_k = DF_k-1 / (1 + y * tau_k). This is the "discount rate"
    BXSL reports for loans valued by yield analysis.

Sources: ICE BofA US High Yield Index option-adjusted spreads (BB, single-B,
CCC and lower, and the whole index), SOFR and 90-day average SOFR, US
Treasury yields, all from FRED.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .curve import Curve, accrual, sofr_basis, treasury_curve
from .data import SOFR, SOFR_AVERAGE, SPREADS
from .loans import Loan

DM_LOW, DM_HIGH = -0.05, 3.0
BISECTIONS = 60


@dataclasses.dataclass(frozen=True)
class Market:
    """The market inputs on one day, as decimals."""

    date: pd.Timestamp
    curve: Curve
    basis: float
    sofr: float
    sofr_average: float
    spreads: dict[str, float]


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
        spreads={name: row[series] / 100 for name, series in SPREADS.items()},
    )


# ---------------------------------------------------------------------------
# One loan at a time: the reference version, easy to check by hand

def price(loan: Loan, mkt: Market, dm: float) -> float:
    """Clean price on mkt.date, percent of par."""
    v = mkt.date
    periods = loan.periods(v)
    if not periods:
        raise ValueError(f"{loan.loan_id} has matured by {v:%Y-%m-%d}")
    first_start = periods[0][0]
    accrued = loan.coupon_rate(mkt.sofr_average) * accrual(first_start, v) if first_start < v else 0.0
    df, pv = 1.0, 0.0
    for start, end in periods:
        from_day = max(start, v)
        forward = mkt.curve.forward(from_day, end) + mkt.basis
        if start < v:
            known, rest = (v - start).days, (end - v).days
            index = (mkt.sofr_average * known + forward * rest) / (known + rest)
        else:
            index = forward
        coupon = loan.coupon_rate(index) * accrual(start, end)
        principal = 1.0 if end == loan.maturity else 0.0
        df /= 1.0 + (forward + dm) * accrual(from_day, end)
        pv += (coupon + principal) * df
    return float(100 * (pv - accrued))


# ---------------------------------------------------------------------------
# Many loans at once. Every loan pays on calendar quarter ends, so on any
# day the periods, forwards and accrual fractions are shared and only the
# last period, the spread, the floor and the DM differ.

@dataclasses.dataclass(frozen=True)
class Book:
    """Terms of many loans as arrays. Rates are decimals."""

    spread: np.ndarray
    floor: np.ndarray
    maturity: np.ndarray  # datetime64[D]

    @classmethod
    def from_frame(cls, loans: pd.DataFrame) -> "Book":
        return cls(
            spread=loans["spread"].to_numpy(dtype=float),
            floor=loans["floor"].to_numpy(dtype=float),
            maturity=pd.to_datetime(loans["maturity"]).to_numpy().astype("datetime64[D]"),
        )

    def __len__(self) -> int:
        return len(self.spread)


@dataclasses.dataclass(frozen=True)
class Flows:
    """One day's projected cash flows for a book, per unit of par: coupons
    and principal by period, the discounting index and accrual fraction of
    each period, and the accrued interest."""

    cash: np.ndarray        # loans x periods
    index: np.ndarray       # loans x periods: F + b, to which the DM is added
    tau: np.ndarray         # loans x periods: actual/360 from max(start, date) to end
    live: np.ndarray        # loans x periods: True for periods the loan has
    accrued: np.ndarray     # loans


def _days(a, b) -> np.ndarray:
    return (np.asarray(b, dtype="datetime64[D]") - np.asarray(a, dtype="datetime64[D]")).astype(float)


def flows(book: Book, mkt: Market) -> Flows:
    v = np.datetime64(mkt.date.date(), "D")
    if (book.maturity <= v).any():
        raise ValueError(f"a loan has matured by {mkt.date:%Y-%m-%d}")
    vt = pd.Timestamp(v)
    start0 = vt if vt.is_quarter_end else vt - pd.offsets.QuarterEnd(1)
    last = pd.Timestamp(book.maturity.max())
    grid = pd.date_range(vt + pd.Timedelta(days=1), last, freq="QE").to_numpy().astype("datetime64[D]")
    n_full = np.searchsorted(grid, book.maturity, side="left")  # grid ends before maturity
    periods = int(n_full.max()) + 1
    loans = len(book)

    ends = np.empty((loans, periods), dtype="datetime64[D]")
    ends[:] = book.maturity[:, None]
    for k in range(periods - 1):
        mask = n_full > k
        ends[mask, k] = grid[k]
    starts = np.empty_like(ends)
    starts[:, 0] = np.datetime64(start0.date(), "D")
    starts[:, 1:] = ends[:, :-1]
    live = np.arange(periods)[None, :] <= n_full[:, None]

    from_day = np.maximum(starts, v)
    t_from = _days(v, from_day) / 365.0
    t_end = _days(v, ends) / 365.0
    span = np.where(live, _days(from_day, ends), 1.0)
    forward = (mkt.curve.df(t_from) / mkt.curve.df(t_end) - 1.0) * 360.0 / span + mkt.basis
    known = _days(starts, v).clip(min=0.0)
    rest = _days(v, ends).clip(min=0.0)
    coupon_index = np.where(known > 0, (mkt.sofr_average * known + forward * rest) / np.maximum(known + rest, 1.0), forward)
    rate = np.maximum(coupon_index, book.floor[:, None]) + book.spread[:, None]
    coupon = rate * _days(starts, ends) / 360.0
    principal = (np.arange(periods)[None, :] == n_full[:, None]).astype(float)
    cash = np.where(live, coupon + principal, 0.0)
    tau = np.where(live, _days(from_day, ends) / 360.0, 0.0)
    accrued_days = _days(starts[:, 0], v).clip(min=0.0)
    accrued = (np.maximum(mkt.sofr_average, book.floor) + book.spread) * accrued_days / 360.0
    return Flows(cash, np.where(live, forward, 0.0), tau, live, accrued)


def prices_from(f: Flows, dm) -> np.ndarray:
    """Clean prices, percent of par, at one DM per loan."""
    dm = np.broadcast_to(np.asarray(dm, dtype=float), f.accrued.shape)
    step = 1.0 + (f.index + dm[:, None]) * f.tau
    df = np.cumprod(1.0 / step, axis=1)
    return 100.0 * ((f.cash * df).sum(axis=1) - f.accrued)


def prices(book: Book, mkt: Market, dm) -> np.ndarray:
    return prices_from(flows(book, mkt), dm)


def solve(f: Flows, target) -> np.ndarray:
    """The DM per loan at which prices_from(f, DM) equals the target price.
    Raises if a target is above the price at DM_LOW or below the price at
    DM_HIGH, where no DM in range reaches it."""
    target = np.asarray(target, dtype=float)
    lo = np.full(target.shape, DM_LOW)
    hi = np.full(target.shape, DM_HIGH)
    bad = np.flatnonzero((prices_from(f, lo) < target) | (prices_from(f, hi) > target))
    if bad.size:
        raise ValueError(f"no discount margin between {DM_LOW:.0%} and {DM_HIGH:.0%} reaches the price of loans {bad.tolist()}")
    for _ in range(BISECTIONS):
        mid = (lo + hi) / 2
        above = prices_from(f, mid) > target
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return (lo + hi) / 2


def calibrate(book: Book, mkt: Market, target) -> np.ndarray:
    """The DM per loan at which the model price equals the target price."""
    return solve(flows(book, mkt), target)


def yields(book: Book, mkt: Market, target) -> np.ndarray:
    """The flat discount rate per loan that gives the target price: the
    same cash flows, discounted with the index set to zero."""
    f = flows(book, mkt)
    return solve(Flows(f.cash, np.zeros_like(f.index), f.tau, f.live, f.accrued), target)


def spread_duration(book: Book, mkt: Market, dm) -> np.ndarray:
    """Price change in points for a 1 percentage point fall in the DM,
    from a 1bp move each way."""
    f = flows(book, mkt)
    dm = np.asarray(dm, dtype=float)
    return (prices_from(f, dm - 0.0001) - prices_from(f, dm + 0.0001)) / 0.0002 / 100.0
