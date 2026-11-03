"""A zero curve from US Treasury constant maturity yields, and the forward
rates that project SOFR.

SOFR swap rates are not free, so the curve is built from Treasury yields and
shifted so that its one-month rate matches SOFR on the valuation date. Over a
few years the gap between bills and SOFR is a few basis points, which the
shift takes out at the short end.

Conventions
    time        years from the curve date, actual days / 365
    bills       the 1-, 3- and 6-month yields are simple rates:
                DF(t) = 1 / (1 + y t)
    one year    the 1-year yield is semiannual: DF(1) = (1 + y/2)^-2
    notes       the 2-, 3-, 5- and 7-year yields are par yields of notes that
                pay semiannual coupons. Par yields are interpolated linearly
                at every half year from 1.5 to 7 years, and each discount
                factor is solved from the par condition
                DF(t_n) = (1 - c/2 * sum of DF(t_i) for i < n) / (1 + c/2)
    zero rates  continuously compounded, z(t) = -ln DF(t) / t, linear in time
                between the knots and flat beyond the first and last
    forwards    simple, actual/360: F(t1, t2) = (DF(t1) / DF(t2) - 1) * 360 / days
    basis       SOFR minus the curve's simple actual/360 rate for the first 30 days

Source: US Treasury par yield curve, as published on FRED (DGS1MO to DGS7).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

BILLS = {"DGS1MO": 1 / 12, "DGS3MO": 0.25, "DGS6MO": 0.5}
ONE_YEAR = "DGS1"
NOTES = {"DGS2": 2.0, "DGS3": 3.0, "DGS5": 5.0, "DGS7": 7.0}
BASIS_DAYS = 30


def years(start, end) -> float:
    """Actual days / 365."""
    return (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.0


def accrual(start, end) -> float:
    """Actual days / 360, the convention for SOFR loans."""
    return (pd.Timestamp(end) - pd.Timestamp(start)).days / 360.0


@dataclasses.dataclass(frozen=True)
class Curve:
    """Continuously compounded zero rates at knot times, from one date."""

    date: pd.Timestamp
    times: np.ndarray
    zeros: np.ndarray

    def zero(self, t):
        return np.interp(t, self.times, self.zeros)

    def df(self, t):
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)

    def df_on(self, date) -> float:
        return float(self.df(years(self.date, date)))

    def forward(self, start, end) -> float:
        """Simple actual/360 forward rate from start to end."""
        days = (pd.Timestamp(end) - pd.Timestamp(start)).days
        if days <= 0:
            raise ValueError("a forward period must end after it starts")
        return (self.df_on(start) / self.df_on(end) - 1.0) * 360.0 / days


def bootstrap(date, bills: dict[float, float], one_year: float, notes: dict[float, float]) -> Curve:
    """The curve from bill yields (tenor in years: simple rate), the 1-year
    yield and note par yields (tenor: yield), all as decimals."""
    if 0.5 not in bills:
        raise ValueError("the 6-month bill yield is needed to start the bootstrap")
    dfs = {t: 1.0 / (1.0 + y * t) for t, y in bills.items()}
    dfs[1.0] = (1.0 + one_year / 2.0) ** -2.0
    par_t = [1.0, *notes]
    par_y = [one_year, *notes.values()]
    coupon_dates = [0.5, 1.0]
    for t in np.arange(1.5, max(notes) + 1e-9, 0.5):
        t = round(float(t), 10)
        c = float(np.interp(t, par_t, par_y))
        annuity = sum(dfs[s] for s in coupon_dates)
        dfs[t] = (1.0 - c / 2.0 * annuity) / (1.0 + c / 2.0)
        coupon_dates.append(t)
    times = np.array(sorted(dfs))
    zeros = np.array([-np.log(dfs[t]) / t for t in times])
    return Curve(pd.Timestamp(date), times, zeros)


def treasury_curve(row: pd.Series, date=None) -> Curve:
    """The curve from one row of FRED Treasury yields in percent. The curve is
    dated `date` if given, otherwise the row's own date, so the same yields
    can be applied on a later day."""
    date = pd.Timestamp(date if date is not None else row.name)
    bills = {tenor: row[name] / 100.0 for name, tenor in BILLS.items()}
    notes = {tenor: row[name] / 100.0 for name, tenor in NOTES.items()}
    return bootstrap(date, bills, row[ONE_YEAR] / 100.0, notes)


def sofr_basis(curve: Curve, sofr_pct: float) -> float:
    """SOFR less the curve's simple rate over the first 30 days, as a decimal."""
    return sofr_pct / 100.0 - curve.forward(curve.date, curve.date + pd.Timedelta(days=BASIS_DAYS))
