import math

import numpy as np
import pandas as pd
import pytest

from private_credit.curve import Curve, accrual, bootstrap, sofr_basis, treasury_curve, years

from conftest import flat_row


def test_flat_par_yields_give_semiannual_discount_factors():
    # A flat 4% par curve: every half-year discount factor is (1.02)^-2t.
    y = 0.04
    curve = bootstrap("2024-03-31", {1 / 12: y, 0.25: y, 0.5: y}, y, {2.0: y, 3.0: y, 5.0: y, 7.0: y})
    for t in (0.5, 1.0, 1.5, 2.0, 3.5, 5.0, 7.0):
        assert curve.df(t) == pytest.approx(1.02 ** (-2 * t), rel=1e-12)


def test_a_two_year_par_bond_reprices_to_par():
    curve = bootstrap("2024-03-31", {1 / 12: 0.053, 0.25: 0.052, 0.5: 0.051}, 0.049, {2.0: 0.045, 3.0: 0.043, 5.0: 0.042, 7.0: 0.043})
    c = 0.045
    value = sum(c / 2 * curve.df(t) for t in (0.5, 1.0, 1.5, 2.0)) + curve.df(2.0)
    assert value == pytest.approx(1.0, abs=1e-12)


def test_bills_are_simple_rates():
    curve = bootstrap("2024-03-31", {1 / 12: 0.05, 0.25: 0.05, 0.5: 0.05}, 0.05, {2.0: 0.05, 3.0: 0.05, 5.0: 0.05, 7.0: 0.05})
    assert curve.df(0.25) == pytest.approx(1 / (1 + 0.05 * 0.25), rel=1e-12)


def test_forward_rate_on_a_flat_continuous_curve():
    # With z = 5% everywhere, the simple actual/360 forward over 91 days is
    # (exp(0.05 * 91/365) - 1) * 360/91.
    curve = Curve(pd.Timestamp("2024-03-31"), np.array([0.1, 10.0]), np.array([0.05, 0.05]))
    f = curve.forward("2024-06-30", "2024-09-29")
    assert f == pytest.approx((math.exp(0.05 * 91 / 365) - 1) * 360 / 91, rel=1e-12)


def test_zero_rates_are_flat_beyond_the_knots():
    curve = Curve(pd.Timestamp("2024-03-31"), np.array([1.0, 2.0]), np.array([0.03, 0.05]))
    assert curve.zero(0.1) == pytest.approx(0.03)
    assert curve.zero(9.0) == pytest.approx(0.05)
    assert curve.zero(1.5) == pytest.approx(0.04)


def test_a_forward_needs_a_period():
    curve = Curve(pd.Timestamp("2024-03-31"), np.array([1.0]), np.array([0.05]))
    with pytest.raises(ValueError):
        curve.forward("2024-06-30", "2024-06-30")


def test_basis_lines_the_first_month_up_with_sofr():
    curve = treasury_curve(flat_row(rate=4.0, sofr=4.3))
    first_month = curve.forward(curve.date, curve.date + pd.Timedelta(days=30))
    assert first_month + sofr_basis(curve, 4.3) == pytest.approx(0.043, abs=1e-15)


def test_curve_can_be_moved_to_another_day():
    row = flat_row("2024-03-31", rate=4.0)
    moved = treasury_curve(row, "2024-06-30")
    assert moved.date == pd.Timestamp("2024-06-30")
    assert moved.df_on("2025-06-30") == pytest.approx(treasury_curve(row).df_on("2025-03-31"), rel=1e-3)


def test_day_counts():
    assert accrual("2024-03-31", "2024-06-30") == pytest.approx(91 / 360)
    assert years("2024-03-31", "2025-03-31") == pytest.approx(365 / 365)
