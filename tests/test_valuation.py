import math

import numpy as np
import pandas as pd
import pytest

from private_credit import valuation as val
from private_credit.curve import accrual
from private_credit.loans import parse_calls

from conftest import flat_row
from test_loans import make_loan


def mkt(date="2024-03-31", **levels) -> val.Market:
    return val.market_inputs(flat_row(date, **levels))


def test_worth_par_on_a_payment_date_when_the_margin_equals_the_spread():
    # Coupon and discount rate are the same projected SOFR plus the same
    # margin, so every period's cash flow discounts back to the principal.
    loan = make_loan(floor=0.0)
    for outstanding in (1.0, 0.9975):
        assert val.price(loan, mkt(), loan.spread, outstanding).clean == pytest.approx(100.0, abs=1e-9)


def test_one_quarter_left_worked_by_hand():
    # Matures at the next quarter end: price = (1 + (F + b + s) tau) / (1 + (F + b + DM) tau).
    loan = make_loan(maturity=pd.Timestamp("2024-06-30"), floor=0.0, calls=parse_calls("2030-01-01:100"))
    m = mkt()
    forward = m.curve.forward("2024-03-31", "2024-06-30") + m.basis
    tau = accrual("2024-03-31", "2024-06-30")
    dm = 0.07
    expected = 100 * (1 + (forward + loan.spread) * tau) / (1 + (forward + dm) * tau)
    assert val.price(loan, m, dm).clean == pytest.approx(expected, rel=1e-12)


def test_price_falls_as_the_margin_rises():
    loan = make_loan()
    prices = [val.price(loan, mkt(), dm).clean for dm in (0.06, 0.07, 0.08, 0.10)]
    assert all(a > b for a, b in zip(prices, prices[1:]))


def test_value_stops_at_the_call_price_when_the_borrower_can_repay_today():
    loan = make_loan(calls=parse_calls("2024-02-15:101;2025-02-15:100"))
    quote = val.price(loan, mkt(), 0.03)
    assert quote.clean == pytest.approx(101.0)
    assert quote.to == "call now"


def test_in_a_no_call_period_the_first_call_date_sets_the_price():
    loan = make_loan(calls=parse_calls("2025-03-31:101"))
    quote = val.price(loan, mkt(), 0.03)
    assert quote.to == "call 2025-03-31"
    assert 101 < quote.clean < val.price(make_loan(calls=parse_calls("2031-01-01:100")), mkt(), 0.03).clean


def test_a_loan_below_par_is_valued_to_maturity():
    assert val.price(make_loan(), mkt(), 0.09).to == "maturity"


def test_floor_adds_value_when_sofr_is_below_it():
    low = mkt(rate=0.25, sofr=0.25)
    with_floor = val.price(make_loan(floor=0.01), low, 0.0575).clean
    without = val.price(make_loan(floor=0.0), low, 0.0575).clean
    assert without == pytest.approx(100.0, abs=1e-9)
    assert with_floor > 100.0


def test_accrued_interest_between_payment_dates():
    m = val.market_inputs(flat_row("2024-05-15", sofr_average=5.0))
    quote = val.price(make_loan(), m, 0.0575, 0.9975)
    assert quote.accrued == pytest.approx(100 * (0.05 + 0.0575) * 45 / 360, rel=1e-12)


def test_calibration_gives_back_the_entry_price():
    loan = make_loan(entry_price=98.5)
    m = val.market_inputs(flat_row("2024-02-15"), "2024-02-15")
    dm0 = val.calibrate(loan, m)
    assert val.price(loan, m, dm0).clean == pytest.approx(98.5, abs=1e-9)
    assert dm0 > loan.spread


def test_calibration_at_par_on_a_quarter_end_gives_the_spread():
    loan = make_loan(entry_date=pd.Timestamp("2024-03-31"), entry_price=100.0, floor=0.0, calls=parse_calls("2024-03-31:102"))
    assert val.calibrate(loan, mkt()) == pytest.approx(loan.spread, abs=1e-10)


def test_calibration_refuses_a_price_above_the_call_price():
    loan = make_loan(entry_date=pd.Timestamp("2024-03-31"), entry_price=103.0, calls=parse_calls("2024-03-31:101"))
    with pytest.raises(ValueError, match="more than the loan can be worth"):
        val.calibrate(loan, mkt())


def test_credit_score_at_the_anchors():
    assert val.credit_score(5.5, 1.75) == pytest.approx(1.0)
    assert val.credit_score(3.5, 3.0) == pytest.approx(0.0)
    assert val.credit_score(7.5, 1.1) == pytest.approx(2.0)
    assert val.credit_score(2.0, 10.0) == pytest.approx(0.0)
    assert val.credit_score(12.0, 0.5) == pytest.approx(2.0)
    assert val.credit_score(4.5, math.inf) == pytest.approx(0.25)


def test_notches():
    assert [val.notch(s) for s in (0, 0.3, 0.7, 1.0, 1.3, 1.7, 2.0)] == ["BB", "BB-", "B+", "B", "B-", "CCC+", "CCC"]


def test_rating_spread_is_interpolated_in_logs():
    m = mkt(bb=2.0, b=3.0, ccc=8.0)
    assert val.rating_spread(1.0, m) == pytest.approx(0.03)
    assert val.rating_spread(0.5, m) == pytest.approx(math.sqrt(0.02 * 0.03))
    assert val.rating_spread(1.5, m) == pytest.approx(math.sqrt(0.03 * 0.08))


def test_discount_margin_moves_with_the_market_and_the_credit():
    entry, now = mkt(b=3.0), mkt(b=3.5)
    # Same credit, half the market move passed through.
    assert val.discount_margin(0.06, 0.5, 1.0, 1.0, entry, now) == pytest.approx(0.06 + 0.5 * 0.005)
    # Credit slips from B to the CCC index at today's spreads, with beta 0.
    worse = val.discount_margin(0.06, 0.0, 1.0, 2.0, entry, now)
    assert worse == pytest.approx(0.06 + (0.08 - 0.035))


def test_interest_coverage_uses_the_loans_coupon():
    loan = make_loan()
    assert val.interest_coverage(loan, 50.0, 300.0, 0.05) == pytest.approx(50 / (300 * (0.05 + 0.0575)))
    assert val.interest_coverage(loan, 50.0, 0.0, 0.05) == math.inf


def test_recovery_worked_by_hand():
    # EV = 30 * 7 * 0.95 = 199.5; less 20 ahead = 179.5; over a 250 facility = 71.8%.
    loan = make_loan(facility=250.0, senior_ahead=20.0, ev_multiple=7.0)
    assert val.ev_coverage(loan, 30.0, 1.0) == pytest.approx(179.5 / 250)
    assert val.recovery_price(loan, 30.0, 1.0) == pytest.approx(71.8)
    assert val.recovery_price(loan, 100.0, 1.0) == 100.0
    assert val.recovery_price(loan, 2.0, 1.0) == 0.0
    assert val.impaired_price(71.8, 0.04, 0.10) == pytest.approx(71.8 * math.exp(-0.14))


def test_market_inputs_are_decimals():
    m = mkt(rate=4.0, bb=2.0, b=3.0, ccc=8.0, hy=3.2, sofr=4.3, sofr_average=4.4)
    assert (m.sofr, m.sofr_average, m.high_yield) == pytest.approx((0.043, 0.044, 0.032))
    assert m.spreads == pytest.approx((0.02, 0.03, 0.08))
    assert np.isfinite(m.basis)
