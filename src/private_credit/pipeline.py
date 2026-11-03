"""Values every loan at every quarter end and explains each change.

The bridge for one loan over one quarter (t0 to t1) revalues it one input at
a time, in this order:

    pull to par     the loan at t1 with every market and credit input held at
                    t0 (yields by tenor, SOFR, index spreads, discount margin),
                    plus the principal paid in the quarter, less its value at t0
    base rates      t1's Treasury curve and SOFR
    market spreads  t1's index spreads, at the borrower's t0 credit score
    credit          the borrower's t1 credit score
    impairment      a move onto or off the recovery method
    income          the interest paid in the quarter
    repayments      for a loan repaid in the quarter, the proceeds less its
                    value at t0

The lines add up to the quarter's total return in dollars: the value at t1
plus everything paid in the quarter, less the value at t0 (or the price paid,
for a loan bought in the quarter). While a loan stays impaired, any change in
its recovery value is credit.

Fund returns are Modified Dietz by quarter, with purchases and payments
weighted by the part of the quarter left after them, and linked across
quarters. IRRs use actual days / 365.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import valuation as val
from .data import HIGH_YIELD, SOFR_AVERAGE, Dataset, full_coverage, market_on
from .loans import Loan, Payment, outstanding_on, payments

BRIDGE_LINES = ["income", "pull_to_par", "base_rates", "market_spreads", "credit", "impairment", "repayments"]
BRIDGE_NAMES = {
    "income": "Income",
    "pull_to_par": "Pull to par",
    "base_rates": "Base rates",
    "market_spreads": "Market spreads",
    "credit": "Credit",
    "impairment": "Impairment",
    "repayments": "Repayments",
}
DM_SHIFT = 0.005
MULTIPLE_SHIFT = 0.5


@dataclasses.dataclass(frozen=True)
class State:
    """One loan on one day. Amounts in millions of dollars, rates as decimals."""

    date: pd.Timestamp
    outstanding: float
    ebitda: float
    net_debt: float
    leverage: float
    coverage: float
    score: float
    dm: float
    ev_coverage: float
    impaired: bool
    recovery: float
    price: float
    to: str
    value: float
    discount_rate: float


class LoanRun:
    """One loan through time: calibration, payments, values and bridges."""

    def __init__(self, loan: Loan, figures: pd.DataFrame, market: pd.DataFrame, beta: float, last: pd.Timestamp):
        self.loan = loan
        self.figures = figures.set_index("quarter").sort_index()[["ebitda", "net_debt"]]
        self.market = market
        self.beta = beta
        self.entry_mkt = val.market_inputs(market_on(market, loan.entry_date), loan.entry_date)
        ebitda, net_debt = self.figures_on(loan.entry_date)
        if val.ev_coverage(loan, ebitda, 1.0) < 1:
            raise ValueError(f"{loan.loan_id} is already impaired at entry: its enterprise value does not cover the facility")
        coverage = val.interest_coverage(loan, ebitda, net_debt, self.entry_mkt.sofr_average)
        self.score0 = val.credit_score(val.leverage(ebitda, net_debt), coverage)
        self.dm0 = val.calibrate(loan, self.entry_mkt)
        self.premium = self.dm0 - val.rating_spread(self.score0, self.entry_mkt)
        self.paid: list[Payment] = payments(loan, market[SOFR_AVERAGE], self.impaired_on, last)

    # -- inputs ---------------------------------------------------------
    def figures_on(self, date) -> tuple[float, float]:
        known = self.figures.loc[: pd.Timestamp(date)]
        if known.empty:
            raise ValueError(f"no borrower figures for {self.loan.loan_id} on or before {pd.Timestamp(date):%Y-%m-%d}")
        row = known.iloc[-1]
        return float(row["ebitda"]), float(row["net_debt"])

    def impaired_on(self, date, outstanding: float) -> bool:
        ebitda, _ = self.figures_on(date)
        return val.ev_coverage(self.loan, ebitda, outstanding) < 1

    def mkt(self, date, levels_from=None) -> val.Market:
        """Market inputs on `date`, with the levels of `levels_from` if given."""
        row = market_on(self.market, levels_from if levels_from is not None else date)
        return val.market_inputs(row, date)

    # -- states -----------------------------------------------------------
    def entry_state(self) -> State:
        loan, mkt = self.loan, self.entry_mkt
        ebitda, net_debt = self.figures_on(loan.entry_date)
        return State(
            date=loan.entry_date, outstanding=1.0, ebitda=ebitda, net_debt=net_debt,
            leverage=val.leverage(ebitda, net_debt),
            coverage=val.interest_coverage(loan, ebitda, net_debt, mkt.sofr_average),
            score=self.score0, dm=self.dm0, ev_coverage=val.ev_coverage(loan, ebitda, 1.0), impaired=False,
            recovery=val.recovery_price(loan, ebitda, 1.0), price=loan.entry_price, to="entry",
            value=loan.entry_price / 100 * loan.hold, discount_rate=mkt.sofr + self.dm0,
        )

    def state(self, date, mkt: val.Market | None = None, figures_date=None, dm_shift: float = 0.0) -> State | None:
        """The loan valued on `date`, or None once it is repaid. Borrower
        figures are the latest on or before figures_date (default: date)."""
        date = pd.Timestamp(date)
        loan = self.loan
        left = outstanding_on(self.paid, date)
        if left <= 1e-12:
            return None
        mkt = mkt or self.mkt(date)
        ebitda, net_debt = self.figures_on(figures_date if figures_date is not None else date)
        lev = val.leverage(ebitda, net_debt)
        coverage = val.interest_coverage(loan, ebitda, net_debt, mkt.sofr_average)
        score = val.credit_score(lev, coverage)
        dm = val.discount_margin(self.dm0, self.beta, self.score0, score, self.entry_mkt, mkt) + dm_shift
        cover = val.ev_coverage(loan, ebitda, left)
        recovery = val.recovery_price(loan, ebitda, left)
        if cover < 1:
            px, to = val.impaired_price(recovery, mkt.sofr, dm), "recovery"
        else:
            quote = val.price(loan, mkt, dm, left)
            px, to = quote.clean, quote.to
        return State(
            date=date, outstanding=left, ebitda=ebitda, net_debt=net_debt, leverage=lev, coverage=coverage,
            score=score, dm=dm, ev_coverage=cover, impaired=cover < 1, recovery=recovery, price=px, to=to,
            value=px / 100 * left * loan.hold, discount_rate=mkt.sofr + dm,
        )

    def value_at(self, mkt: val.Market, dm: float, outstanding: float) -> float:
        """Yield-method value in dollars."""
        return val.price(self.loan, mkt, dm, outstanding).clean / 100 * outstanding * self.loan.hold

    # -- cash and bridge --------------------------------------------------
    def cash(self, t0, t1) -> tuple[float, float]:
        """Interest and principal paid after t0 up to and including t1, in dollars."""
        hold = self.loan.hold
        inside = [p for p in self.paid if pd.Timestamp(t0) < p.date <= pd.Timestamp(t1)]
        return sum(p.interest for p in inside) * hold, sum(p.principal for p in inside) * hold

    def bridge(self, s0: State, s1: State | None, t1) -> dict:
        """The quarter's change from state s0 to state s1 (None if the loan was
        repaid or matured by t1), split into the bridge lines."""
        t1 = pd.Timestamp(t1)
        interest, principal = self.cash(s0.date, t1)
        lines = dict.fromkeys(BRIDGE_LINES, 0.0)
        lines["income"] = interest
        if s1 is None:
            lines["repayments"] = principal - s0.value
            end = 0.0
        elif s0.impaired and s1.impaired:
            lines["credit"] = s1.value + principal - s0.value
            end = s1.value
        elif s0.impaired:
            lines["impairment"] = s1.value + principal - s0.value
            end = s1.value
        else:
            held = self.value_at(self.mkt(t1, levels_from=s0.date), s0.dm, s1.outstanding)
            rates = self.value_at(self.mkt(t1), s0.dm, s1.outstanding)
            mkt1 = self.mkt(t1)
            dm_spreads = val.discount_margin(self.dm0, self.beta, self.score0, s0.score, self.entry_mkt, mkt1)
            spreads = self.value_at(mkt1, dm_spreads, s1.outstanding)
            credit = self.value_at(mkt1, s1.dm, s1.outstanding)
            lines["pull_to_par"] = held + principal - s0.value
            lines["base_rates"] = rates - held
            lines["market_spreads"] = spreads - rates
            lines["credit"] = credit - spreads
            lines["impairment"] = s1.value - credit
            end = s1.value
        total = end + interest + principal - s0.value
        return {**lines, "total": total, "start": s0.value, "end": end, "interest": interest, "principal": principal}


# ---------------------------------------------------------------------------
# Returns

def xirr(dates, flows) -> float:
    """The annual rate r at which sum(flow / (1 + r)^(days / 365)) is zero."""
    dates = pd.DatetimeIndex(dates)
    flows = np.asarray(flows, dtype=float)
    t = (dates - dates.min()).days.to_numpy() / 365.0

    def npv(r: float) -> float:
        return float(np.sum(flows / (1.0 + r) ** t))

    if not (flows > 0).any() or not (flows < 0).any():
        raise ValueError("an IRR needs money both paid and received")
    return float(brentq(npv, -0.99, 10.0, xtol=1e-12, maxiter=500))


def modified_dietz(start: float, end: float, flows: list[tuple[pd.Timestamp, float]], t0, t1) -> float:
    """Return over (t0, t1] with external flows into the book (purchases
    positive, money paid out negative), each weighted by the share of the
    period left after it."""
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    days = (t1 - t0).days
    net = sum(f for _, f in flows)
    weighted = sum(f * (t1 - d).days / days for d, f in flows)
    base = start + weighted
    if base <= 0:
        raise ValueError(f"no capital invested in the period to {t1:%Y-%m-%d}")
    return (end - start - net) / base


# ---------------------------------------------------------------------------
# The whole book

@dataclasses.dataclass
class Results:
    beta: float
    quarters: list[pd.Timestamp]
    runs: dict[str, LoanRun]
    marks: pd.DataFrame
    bridge: pd.DataFrame
    fund: pd.DataFrame
    cash: pd.DataFrame
    loans: pd.DataFrame
    stress: pd.DataFrame
    level3: pd.DataFrame
    sensitivity: pd.DataFrame
    fund_irr: float


def valuation_dates(dataset: Dataset) -> list[pd.Timestamp]:
    """Quarter ends from the one before the first loan was made to the last
    one the market data and the borrower figures both reach."""
    first_entry = dataset.loans["entry_date"].min()
    _, last_market = full_coverage(dataset.market)
    reported = dataset.borrowers.groupby("loan_id")["quarter"].max()
    still_held = dataset.loans.loc[dataset.loans["repaid_on"].isna(), "loan_id"]
    last_figures = reported.reindex(still_held).min() if len(still_held) else reported.max()
    if pd.isna(last_figures):
        raise ValueError("a loan that is still held has no borrower figures")
    last = min(last_market, last_figures)
    start = first_entry - pd.offsets.QuarterEnd(1)
    ends = list(pd.date_range(start, last, freq="QE"))
    if len(ends) < 2:
        raise ValueError("the market data and borrower figures do not reach a quarter end after the first loan")
    return ends


def run(dataset: Dataset, beta: float = 1.0) -> Results:
    quarters = valuation_dates(dataset)
    last = quarters[-1]
    loans = [Loan.from_row(row) for _, row in dataset.loans.iterrows()]
    runs = {
        loan.loan_id: LoanRun(loan, dataset.borrowers[dataset.borrowers["loan_id"] == loan.loan_id], dataset.market, beta, last)
        for loan in loans
    }
    marks, bridges, cash_rows = [], [], []
    states: dict[tuple[str, pd.Timestamp], State | None] = {}
    for loan_id, lr in runs.items():
        loan = lr.loan
        for t0, t1 in zip(quarters[:-1], quarters[1:]):
            if loan.entry_date > t1:
                continue
            if loan.entry_date > t0:
                s0 = lr.entry_state()
            else:
                s0 = states.get((loan_id, t0))
                if s0 is None:
                    continue
            s1 = lr.state(t1)
            states[(loan_id, t1)] = s1
            b = lr.bridge(s0, s1, t1)
            bridges.append({"loan_id": loan_id, "quarter": t1, "bought": loan.entry_date > t0, **b})
            if s1 is not None:
                marks.append({"loan_id": loan_id, "quarter": t1, **dataclasses.asdict(s1)})
        for p in lr.paid:
            cash_rows.append({
                "loan_id": loan_id, "date": p.date, "interest": p.interest * loan.hold, "principal": p.principal * loan.hold,
                "index": p.index, "missed": p.missed, "repaid": p.repaid,
            })
    marks = pd.DataFrame(marks).drop(columns=["date"])
    bridge = pd.DataFrame(bridges)
    cash = pd.DataFrame(cash_rows).sort_values(["date", "loan_id"]).reset_index(drop=True)
    fund = fund_table(dataset, runs, quarters, marks, bridge)
    fund_irr = book_irr(runs, marks, last)
    return Results(
        beta=beta, quarters=quarters, runs=runs, marks=marks, bridge=bridge, fund=fund, cash=cash,
        loans=loan_table(runs, marks, last), stress=stress_table(runs, quarters, states, dataset.market),
        level3=level3_table(runs, marks, last), sensitivity=sensitivity_table(runs, last, states), fund_irr=fund_irr,
    )


def fund_table(dataset: Dataset, runs: dict[str, LoanRun], quarters, marks: pd.DataFrame, bridge: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t0, t1 in zip(quarters[:-1], quarters[1:]):
        b = bridge[bridge["quarter"] == t1]
        m = marks[marks["quarter"] == t1]
        flows = []
        for _, r in b.iterrows():
            lr = runs[r["loan_id"]]
            if r["bought"]:
                flows.append((lr.loan.entry_date, r["start"]))
            for p in lr.paid:
                if t0 < p.date <= t1:
                    flows.append((p.date, -(p.interest + p.principal) * lr.loan.hold))
        start = b.loc[~b["bought"], "start"].sum()
        end = b["end"].sum()
        par = (m["outstanding"] * m["loan_id"].map(lambda i: runs[i].loan.hold)).sum()
        performing = m[~m["impaired"]]
        sofr_average = market_on(dataset.market, t1)[SOFR_AVERAGE] / 100
        coupons = sum(
            s["outstanding"] * runs[s["loan_id"]].loan.hold * runs[s["loan_id"]].loan.coupon_rate(sofr_average)
            for _, s in performing.iterrows()
        )
        row = {
            "quarter": t1,
            "loans": len(m),
            "par": par,
            "value": end,
            "price": 100 * end / par if par else np.nan,
            "purchases": b.loc[b["bought"], "start"].sum(),
            "interest": b["interest"].sum(),
            "principal": b["principal"].sum(),
            "return": modified_dietz(start, end, flows, t0, t1),
            "dm": np.average(performing["dm"], weights=performing["value"]) if len(performing) else np.nan,
            "discount_rate": np.average(performing["discount_rate"], weights=performing["value"]) if len(performing) else np.nan,
            "non_accrual": int(m["impaired"].sum()),
            "non_accrual_value": m.loc[m["impaired"], "value"].sum(),
            "sofr_average": sofr_average,
            "income_yield": coupons / end if end else np.nan,
        }
        for line in BRIDGE_LINES:
            row[line] = b[line].sum()
        row["total"] = b["total"].sum()
        rows.append(row)
    fund = pd.DataFrame(rows)
    fund["growth"] = (1 + fund["return"]).cumprod()
    return fund


def book_irr(runs: dict[str, LoanRun], marks: pd.DataFrame, last) -> float:
    dates, flows = [], []
    for loan_id, lr in runs.items():
        dates.append(lr.loan.entry_date)
        flows.append(-lr.loan.entry_price / 100 * lr.loan.hold)
        for p in lr.paid:
            dates.append(p.date)
            flows.append((p.interest + p.principal) * lr.loan.hold)
    held = marks[marks["quarter"] == last]
    dates.append(last)
    flows.append(held["value"].sum())
    return xirr(dates, flows)


def loan_irr(lr: LoanRun, end_value: float, last) -> float:
    dates = [lr.loan.entry_date] + [p.date for p in lr.paid]
    flows = [-lr.loan.entry_price / 100 * lr.loan.hold] + [(p.interest + p.principal) * lr.loan.hold for p in lr.paid]
    if end_value > 0:
        dates.append(last)
        flows.append(end_value)
    return xirr(dates, flows)


def loan_table(runs: dict[str, LoanRun], marks: pd.DataFrame, last) -> pd.DataFrame:
    """One row per loan: its terms, where it started and where it is now."""
    rows = []
    for loan_id, lr in runs.items():
        loan = lr.loan
        now = marks[(marks["loan_id"] == loan_id) & (marks["quarter"] == last)]
        entry = lr.entry_state()
        row = {
            "loan_id": loan_id, "borrower": loan.borrower, "sector": loan.sector, "hold": loan.hold,
            "entry_date": loan.entry_date, "entry_price": loan.entry_price, "spread": loan.spread,
            "dm0": lr.dm0, "premium": lr.premium, "score0": lr.score0, "notch0": val.notch(lr.score0),
            "leverage0": entry.leverage, "coverage0": entry.coverage,
        }
        if now.empty:
            repaid = [p for p in lr.paid if p.repaid]
            row.update({
                "status": "repaid" if repaid else "matured",
                "repaid_on": repaid[-1].date if repaid else loan.maturity,
                "price": loan.repaid_price if repaid else 100.0, "value": 0.0,
                "irr": loan_irr(lr, 0.0, last),
            })
        else:
            s = now.iloc[0]
            row.update({
                "status": "non-accrual" if s["impaired"] else "performing", "repaid_on": pd.NaT,
                "score": s["score"], "notch": val.notch(s["score"]), "leverage": s["leverage"], "coverage": s["coverage"],
                "ev_coverage": s["ev_coverage"], "dm": s["dm"], "price": s["price"], "to": s["to"], "value": s["value"],
                "irr": loan_irr(lr, s["value"], last),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def stress_table(runs: dict[str, LoanRun], quarters, states, market: pd.DataFrame) -> pd.DataFrame:
    """For each quarter, the book revalued on the day the high yield index
    spread was widest, against its values at the start and end of the
    quarter. Only loans held through the whole quarter count, valued on the
    borrower figures known at the start of it."""
    rows = []
    for t0, t1 in zip(quarters[:-1], quarters[1:]):
        window = market.loc[(market.index > t0) & (market.index <= t1), HIGH_YIELD].dropna()
        if window.empty:
            continue
        day = window.idxmax()
        start = widest = end = 0.0
        count = 0
        for loan_id, lr in runs.items():
            s0, s1 = states.get((loan_id, t0)), states.get((loan_id, t1))
            if s0 is None or s1 is None:
                continue
            if day >= t1:
                value = s1.value
            else:
                mkt = lr.mkt(day)
                dm = val.discount_margin(lr.dm0, lr.beta, lr.score0, s0.score, lr.entry_mkt, mkt)
                if s0.impaired:
                    px = val.impaired_price(s0.recovery, mkt.sofr, dm)
                else:
                    px = val.price(lr.loan, mkt, dm, s0.outstanding).clean
                value = px / 100 * s0.outstanding * lr.loan.hold
            start += s0.value
            widest += value
            end += s1.value
            count += 1
        if count:
            rows.append({"quarter": t1, "day": day, "loans": count, "start": start, "widest": widest, "end": end,
                         "widest_change": widest / start - 1, "end_change": end / start - 1})
    return pd.DataFrame(rows)


def level3_table(runs: dict[str, LoanRun], marks: pd.DataFrame, last) -> pd.DataFrame:
    """The disclosure a fund makes for fair values built on unobservable
    inputs: technique, input, range and value-weighted average."""
    now = marks[marks["quarter"] == last]
    rows = []
    performing = now[~now["impaired"]]
    if len(performing):
        rate = performing["discount_rate"]
        rows.append({
            "technique": "Yield analysis", "loans": len(performing), "value": performing["value"].sum(),
            "input": "Discount rate", "low": rate.min(), "high": rate.max(),
            "average": np.average(rate, weights=performing["value"]),
        })
    impaired = now[now["impaired"]]
    if len(impaired):
        multiple = impaired["loan_id"].map(lambda i: runs[i].loan.ev_multiple)
        rows.append({
            "technique": "Recovery analysis", "loans": len(impaired), "value": impaired["value"].sum(),
            "input": "EBITDA multiple", "low": multiple.min(), "high": multiple.max(),
            "average": np.average(multiple, weights=impaired["value"]),
        })
    return pd.DataFrame(rows)


def sensitivity_table(runs: dict[str, LoanRun], last, states) -> pd.DataFrame:
    """Value change at the last quarter end for a 50bp move in every
    discount margin, and for a half-turn move in the multiple behind each
    impaired loan's recovery."""
    rows = []
    for loan_id, lr in runs.items():
        s = states.get((loan_id, last))
        if s is None:
            continue
        mkt = lr.mkt(last)
        row = {"loan_id": loan_id, "value": s.value, "impaired": s.impaired, "ev_multiple": lr.loan.ev_multiple}
        if s.impaired:
            for name, shift in (("down", -MULTIPLE_SHIFT), ("up", MULTIPLE_SHIFT)):
                loan = dataclasses.replace(lr.loan, ev_multiple=lr.loan.ev_multiple + shift)
                recovery = val.recovery_price(loan, s.ebitda, s.outstanding)
                px = val.impaired_price(recovery, mkt.sofr, s.dm)
                row[f"multiple_{name}"] = px / 100 * s.outstanding * lr.loan.hold - s.value
            row["dm_up"] = val.impaired_price(s.recovery, mkt.sofr, s.dm + DM_SHIFT) / 100 * s.outstanding * lr.loan.hold - s.value
            row["dm_down"] = val.impaired_price(s.recovery, mkt.sofr, s.dm - DM_SHIFT) / 100 * s.outstanding * lr.loan.hold - s.value
        else:
            row["dm_up"] = lr.value_at(mkt, s.dm + DM_SHIFT, s.outstanding) - s.value
            row["dm_down"] = lr.value_at(mkt, s.dm - DM_SHIFT, s.outstanding) - s.value
        rows.append(row)
    return pd.DataFrame(rows)


def smoothing(dataset: Dataset, betas=(1.0, 0.5, 0.0), base: Results | None = None) -> pd.DataFrame:
    """The same book valued with different shares of the market's spread
    moves passed through: the volatility of quarterly returns, the worst
    quarter, the return over the whole period and the largest fall on a
    widest-spread day."""
    rows = []
    for beta in betas:
        r = base if base is not None and beta == base.beta else run(dataset, beta)
        returns = r.fund["return"]
        stress = r.stress["widest_change"] if len(r.stress) else pd.Series(dtype=float)
        rows.append({
            "beta": beta,
            "volatility": returns.iloc[1:].std(ddof=1) * 2,
            "worst_quarter": returns.min(),
            "worst_quarter_label": quarter_label(r.fund.loc[returns.idxmin(), "quarter"]),
            "total_return": r.fund["growth"].iloc[-1] - 1,
            "irr": r.fund_irr,
            "worst_day_change": stress.min() if len(stress) else np.nan,
            "value": r.fund["value"].iloc[-1],
            "returns": returns.to_numpy(),
        })
    return pd.DataFrame(rows)


def quarter_label(date) -> str:
    date = pd.Timestamp(date)
    return f"Q{(date.month - 1) // 3 + 1} {date.year}"
