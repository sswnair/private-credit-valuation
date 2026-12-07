import numpy as np
import pandas as pd
import pytest

from private_credit import valuation as val
from private_credit.data import market_on
from private_credit.loans import Loan

from conftest import flat_row, moving_market


def terms(rows):
    frame = pd.DataFrame(rows, columns=["spread", "floor", "maturity"])
    frame["maturity"] = pd.to_datetime(frame["maturity"])
    return frame


def test_a_loan_is_worth_par_on_a_payment_date_when_the_dm_is_its_spread():
    # Each period's coupon (F + b + s) * tau is exactly what discounting at
    # F + b + s takes off, so the cash flows telescope back to par.
    mkt = val.market_inputs(flat_row("2025-03-31", rate=4.0), "2025-03-31")
    loan = Loan("a", "A", "Software", 0.05, 0.0075, pd.Timestamp("2028-03-31"))
    assert val.price(loan, mkt, 0.05) == pytest.approx(100.0, abs=1e-10)
    book = val.Book.from_frame(terms([(0.05, 0.0075, "2028-03-31"), (0.0625, 0.01, "2029-08-15")]))
    assert val.prices(book, mkt, book.spread) == pytest.approx([100.0, 100.0], abs=1e-10)


def test_the_array_pricer_matches_the_loan_by_loan_one():
    market = moving_market()
    for day in ("2025-05-15", "2025-06-30", "2026-02-27"):
        mkt = val.market_inputs(market_on(market, day), day)
        rows = [(0.05, 0.0075, "2029-06-30"), (0.0575, 0.06, "2027-11-20"), (0.045, 0.0, "2026-09-30"),
                (0.07, 0.01, pd.Timestamp(day) + pd.Timedelta(days=40))]
        frame = terms(rows)
        book = val.Book.from_frame(frame)
        dm = np.array([0.055, 0.05, 0.08, 0.06])
        vector = val.prices(book, mkt, dm)
        for i, r in frame.iterrows():
            one = val.price(Loan(str(i), "x", "x", r["spread"], r["floor"], r["maturity"]), mkt, dm[i])
            assert vector[i] == pytest.approx(one, abs=1e-9)


def test_hand_worked_two_quarter_loan():
    # Two quarters of 0.25: coupons of 2% and par at the end, the index at
    # 4%. At a DM of 4% each quarter discounts at 1.02, so the loan is worth
    # 0.02/1.02 + 1.02/1.02^2 = 1, that is 100.
    f = val.Flows(
        cash=np.array([[0.02, 1.02]]), index=np.array([[0.04, 0.04]]), tau=np.array([[0.25, 0.25]]),
        live=np.array([[True, True]]), accrued=np.array([0.0]),
    )
    assert val.prices_from(f, [0.04])[0] == pytest.approx(100.0)
    assert val.solve(f, [100.0])[0] == pytest.approx(0.04, abs=1e-12)
    # at a DM of 6%: 0.02/1.025 + 1.02/1.025^2 = 0.990482...
    assert val.prices_from(f, [0.06])[0] == pytest.approx(100 * (0.02 / 1.025 + 1.02 / 1.025 ** 2))


def test_calibration_reprices_to_the_mark():
    market = moving_market()
    mkt = val.market_inputs(market_on(market, "2025-09-30"), "2025-09-30")
    book = val.Book.from_frame(terms([(0.05, 0.0075, "2029-06-30"), (0.0575, 0.01, "2030-03-15"), (0.065, 0.01, "2027-08-31")]))
    target = np.array([99.0, 101.25, 72.0])
    dm = val.calibrate(book, mkt, target)
    assert val.prices(book, mkt, dm) == pytest.approx(target, abs=1e-8)
    assert dm[0] > 0.05 and dm[1] < 0.0575  # below par: DM above the spread; above par: below it
    with pytest.raises(ValueError):
        val.calibrate(book, mkt, np.array([99.0, 150.0, 72.0]))


def test_yield_is_the_flat_rate_for_the_same_price():
    market = moving_market()
    mkt = val.market_inputs(market_on(market, "2025-09-30"), "2025-09-30")
    book = val.Book.from_frame(terms([(0.05, 0.0075, "2029-06-30")]))
    y = val.yields(book, mkt, [97.0])[0]
    dm = val.calibrate(book, mkt, [97.0])[0]
    f = val.flows(book, mkt)
    live = f.index[f.live]
    # the flat rate sits inside the range of index + DM over the loan's life
    assert live.min() + dm - 1e-6 <= y <= live.max() + dm + 1e-6


def test_spread_duration_is_positive_and_shorter_than_the_life():
    mkt = val.market_inputs(flat_row("2025-03-31", rate=4.0), "2025-03-31")
    book = val.Book.from_frame(terms([(0.05, 0.0075, "2028-03-31"), (0.05, 0.0075, "2026-03-31")]))
    d = val.spread_duration(book, mkt, book.spread)
    assert 2.5 < d[0] < 3.0 and 0.9 < d[1] < 1.0


def test_market_inputs_are_decimals():
    row = flat_row("2025-03-31", rate=4.0, bb=2.0, b=3.0, ccc=8.0, hy=3.2, sofr=4.3)
    mkt = val.market_inputs(row)
    assert mkt.spreads == pytest.approx({"BB": 0.02, "B": 0.03, "CCC": 0.08, "HY": 0.032})
    assert mkt.sofr == pytest.approx(0.043)
    assert mkt.basis + mkt.curve.forward(mkt.date, mkt.date + pd.Timedelta(days=30)) == pytest.approx(0.043)
