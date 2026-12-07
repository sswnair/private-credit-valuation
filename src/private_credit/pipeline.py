"""Calibrates BXSL's first lien loans to its marks at every quarter end,
re-marks them with the market, and checks the re-marks against the next
quarter's marks.

Calibration
    At each quarter end, every performing loan gets the discount margin DM0
    that prices it at BXSL's mark (valuation.py). Loans on non-accrual, and
    loans due within MIN_LIFE_DAYS, are held at their mark: the yield method
    does not describe them.

Re-marking from t0 to t
    The change in a loan's price splits into three steps, each repricing
    with one more input moved to day t:
        carry     the loan at t with the curve, SOFR and DM0 of t0 (time
                  passing alone: pull to par and roll down the curve)
        rates     the curve and SOFR of t, DM0 unchanged
        spreads   DM0 + (S_t - S_0), the index spread's full move
    The spreads step (spread_effect) is priced at full pass-through (beta = 1). At any other
    beta it is scaled: beta * spreads. Over a quarter the DM moves by well
    under a point, where price is close to linear in the DM.

Backtest
    For each pair of quarter ends no more than MAX_GAP_DAYS apart, the
    loans calibrated at t0 are matched by loan key to BXSL's marks at t1,
    on non-accrual or not. Loans repaid or amended in between drop out.
        actual          price at t1 - price at t0, in points
        loan-specific   actual - carry - rates - beta * spread_effect
    beta is fitted by least squares on all matched loans, each weighted by
    its par within its quarter, and held between 0 and 1:
        beta = sum(w * x * y) / sum(w * x^2),  x = spread_effect, y = actual - carry - rates
    Each quarter is also predicted with beta fitted on the other quarters
    only (leave one out), so its errors are out of sample.

Live
    The last quarter's loans are re-marked every business day from the
    quarter end to the last day with market data, at full pass-through and
    at the fitted beta. Dollar amounts are par times the price change.
    Per share figures divide by the shares outstanding at the quarter end,
    net assets / NAV per share.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from . import valuation as val
from .data import Dataset, market_on
from .loans import book

MIN_LIFE_DAYS = 92
MAX_GAP_DAYS = 100
INDEX = "B"
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclasses.dataclass
class Quarter:
    """One quarter end: every first lien SOFR loan, and the performing ones
    calibrated (dm0, yield0, duration0)."""

    date: pd.Timestamp
    loans: pd.DataFrame
    performing: pd.DataFrame
    held: pd.DataFrame
    market: val.Market


def calibrate_quarter(date, schedule: pd.DataFrame, market: pd.DataFrame) -> Quarter:
    date = pd.Timestamp(date)
    loans = book(schedule)
    life = (loans["maturity"] - date).dt.days
    ok = ~loans["non_accrual"] & (life > MIN_LIFE_DAYS)
    performing = loans[ok].reset_index(drop=True)
    held = loans[~ok].reset_index(drop=True)
    mkt = val.market_inputs(market_on(market, date), date)
    if not performing.empty:
        b = val.Book.from_frame(performing)
        target = performing["price"].to_numpy()
        performing["dm0"] = val.calibrate(b, mkt, target)
        performing["yield0"] = val.yields(b, mkt, target)
        performing["duration0"] = val.spread_duration(b, mkt, performing["dm0"].to_numpy())
    return Quarter(date, loans, performing, held, mkt)


def roll(q: Quarter, market: pd.DataFrame, date, index: str = INDEX) -> pd.DataFrame:
    """Each performing loan of quarter q re-marked on `date`, in the three
    steps: price_carry, price_rates and price_market (full pass-through),
    and the changes carry, rates and spread_effect in points."""
    date = pd.Timestamp(date)
    loans = q.performing
    b = val.Book.from_frame(loans)
    dm0 = loans["dm0"].to_numpy()
    held_still = val.market_inputs(market_on(market, q.date), date)
    now = val.market_inputs(market_on(market, date), date)
    move = now.spreads[index] - q.market.spreads[index]
    out = loans[["loan_id", "issuer", "industry", "par", "fair_value", "price", "dm0", "yield0", "duration0"]].copy()
    out["price_carry"] = val.prices(b, held_still, dm0)
    out["price_rates"] = val.prices(b, now, dm0)
    out["price_market"] = val.prices(b, now, dm0 + move)
    out["carry"] = out["price_carry"] - out["price"]
    out["rates"] = out["price_rates"] - out["price_carry"]
    out["spread_effect"] = out["price_market"] - out["price_rates"]
    return out


def fit_beta(frame: pd.DataFrame) -> float:
    """Least squares beta, par-weighted within each quarter, held in [0, 1]."""
    if frame.empty:
        return float("nan")
    w = frame["par"] / frame.groupby("quarter")["par"].transform("sum")
    x = frame["spread_effect"]
    y = frame["actual"] - frame["carry"] - frame["rates"]
    denom = float((w * x * x).sum())
    if denom == 0:
        return 0.0
    return float(min(max((w * x * y).sum() / denom, 0.0), 1.0))


def weighted(values, weights) -> float:
    weights = np.asarray(weights, dtype=float)
    return float(np.average(np.asarray(values, dtype=float), weights=weights)) if weights.sum() > 0 else float("nan")


@dataclasses.dataclass
class Backtest:
    loans: pd.DataFrame     # one row per matched loan and quarter
    quarters: pd.DataFrame  # one row per quarter
    beta: float             # fitted on every quarter
    betas: pd.DataFrame     # mean absolute error at fixed betas


def backtest(quarters: list[Quarter], market: pd.DataFrame, index: str = INDEX) -> Backtest:
    rows = []
    for q0, q1 in zip(quarters, quarters[1:]):
        if (q1.date - q0.date).days > MAX_GAP_DAYS or q0.performing.empty:
            continue
        r = roll(q0, market, q1.date, index)
        later = q1.loans[["loan_id", "price", "non_accrual"]].rename(columns={"price": "price1", "non_accrual": "non_accrual1"})
        m = r.merge(later, on="loan_id", how="inner")
        m["quarter"] = f"{q0.date:%Y-%m-%d}"
        m["date1"] = q1.date
        m["actual"] = m["price1"] - m["price"]
        m["book_fair_value"] = q0.performing["fair_value"].sum()
        rows.append(m)
    if not rows:
        empty = pd.DataFrame()
        return Backtest(empty, empty, float("nan"), empty)
    loans = pd.concat(rows, ignore_index=True)
    beta = fit_beta(loans)
    loans["beta_loo"] = loans["quarter"].map({q: fit_beta(loans[loans["quarter"] != q]) for q in loans["quarter"].unique()})
    loans["market_fit"] = beta * loans["spread_effect"]
    loans["loan_specific"] = loans["actual"] - loans["carry"] - loans["rates"] - loans["market_fit"]
    loans["predicted_loo"] = loans["carry"] + loans["rates"] + loans["beta_loo"] * loans["spread_effect"]
    loans["predicted_full"] = loans["carry"] + loans["rates"] + loans["spread_effect"]

    def summary(g: pd.DataFrame) -> pd.Series:
        w = g["par"]
        dollars = lambda col: float((g["par"] * g[col]).sum() / 100)
        error = lambda pred: weighted((g["actual"] - pred).abs(), w)
        return pd.Series({
            "date1": g["date1"].iloc[0],
            "loans": len(g),
            "matched_share": g["fair_value"].sum() / g["book_fair_value"].iloc[0],
            "par": float(w.sum()),
            "price0": weighted(g["price"], w),
            "price1": weighted(g["price1"], w),
            "actual": weighted(g["actual"], w),
            "carry": weighted(g["carry"], w),
            "rates": weighted(g["rates"], w),
            "spread_effect": weighted(g["spread_effect"], w),
            "market_fit": weighted(g["market_fit"], w),
            "loan_specific": weighted(g["loan_specific"], w),
            "actual_usd": dollars("actual"),
            "spread_effect_usd": dollars("spread_effect"),
            "loan_specific_usd": dollars("loan_specific"),
            "beta_loo": float(g["beta_loo"].iloc[0]),
            "error_flat": error(0.0),
            "error_loo": error(g["predicted_loo"]),
            "error_full": error(g["predicted_full"]),
            "median_change": float(g["actual"].median()),
            "down_5": int((g["actual"] < -5).sum()),
            "worst10_usd": float((g["par"] * g["loan_specific"] / 100).nsmallest(10).sum()),
            "new_non_accrual": int(g["non_accrual1"].sum()),
        })

    table = loans.groupby("quarter", sort=True).apply(summary, include_groups=False).reset_index()
    grid = []
    for b_ in BETAS:
        pred = loans["carry"] + loans["rates"] + b_ * loans["spread_effect"]
        err = loans.assign(e=(loans["actual"] - pred).abs()).groupby("quarter").apply(lambda g: weighted(g["e"], g["par"]), include_groups=False)
        grid.append({"beta": b_, "error": float(err.mean())})
    grid.append({"beta": float("nan"), "error": float(table["error_flat"].mean())})
    return Backtest(loans, table, beta, pd.DataFrame(grid))


@dataclasses.dataclass
class Live:
    start: pd.Timestamp
    end: pd.Timestamp
    loans: pd.DataFrame   # each performing loan re-marked on `end`
    path: pd.DataFrame    # book price by day, full pass-through and fitted beta
    held: pd.DataFrame
    beta: float
    shares: float


def live(q: Quarter, market: pd.DataFrame, beta: float, fund: pd.DataFrame, index: str = INDEX) -> Live:
    end = market.index[-1]
    r = roll(q, market, end, index)
    r["price_fit"] = r["price_rates"] + beta * r["spread_effect"]
    b = val.Book.from_frame(q.performing)
    dm0 = q.performing["dm0"].to_numpy()
    par = q.performing["par"].to_numpy()
    days = [d for d in market.index if q.date < d <= end]
    path = [{"date": q.date, "full": weighted(q.performing["price"], par), "fit": weighted(q.performing["price"], par)}]
    for day in days:
        mkt = val.market_inputs(market_on(market, day), day)
        move = mkt.spreads[index] - q.market.spreads[index]
        rates_only = val.prices(b, mkt, dm0)
        full = val.prices(b, mkt, dm0 + move)
        path.append({"date": day, "full": weighted(full, par), "fit": weighted(rates_only + beta * (full - rates_only), par)})
    row = fund.set_index("date").loc[q.date] if q.date in set(fund["date"]) else None
    shares = float(row["net_assets"] / row["nav_per_share"]) if row is not None else float("nan")
    return Live(q.date, end, r, pd.DataFrame(path).set_index("date"), q.held, beta, shares)


def level3(quarters: list[Quarter], fund: pd.DataFrame) -> pd.DataFrame:
    """Calibrated yields next to the discount rates BXSL reported for first
    lien loans valued by yield analysis."""
    f = fund.set_index("date")
    rows = []
    for q in quarters:
        p = q.performing
        if p.empty:
            continue
        rows.append({
            "date": q.date,
            "loans": len(p),
            "yield_average": weighted(p["yield0"], p["fair_value"]),
            "yield_low": float(p["yield0"].quantile(0.05)),
            "yield_high": float(p["yield0"].quantile(0.95)),
            "dm_average": weighted(p["dm0"], p["fair_value"]),
            "bxsl_average": f["l3_yield_average"].get(q.date, np.nan),
            "bxsl_low": f["l3_yield_min"].get(q.date, np.nan),
            "bxsl_high": f["l3_yield_max"].get(q.date, np.nan),
        })
    return pd.DataFrame(rows)


@dataclasses.dataclass
class Results:
    quarters: list[Quarter]
    backtest: Backtest
    live: Live
    level3: pd.DataFrame
    fund: pd.DataFrame
    index: str


def run(dataset: Dataset, index: str = INDEX) -> Results:
    first_market = dataset.market.dropna().index[0]
    dates = [d for d in sorted(dataset.schedules) if d >= first_market and d <= dataset.market.index[-1]]
    if not dates:
        raise ValueError("no schedule date falls inside the market data")
    quarters = [calibrate_quarter(d, dataset.schedules[d], dataset.market) for d in dates]
    bt = backtest(quarters, dataset.market, index)
    beta = bt.beta if np.isfinite(bt.beta) else 0.0
    lv = live(quarters[-1], dataset.market, beta, dataset.fund, index)
    return Results(quarters, bt, lv, level3(quarters, dataset.fund), dataset.fund, index)
