"""Tests for chemeco.economics."""

import math

import numpy as np
import pytest

from chemeco.economics import (
    ProjectCashFlow,
    cepci_adjust,
    discounted_cash_flow_rate_of_return,
    macrs_depreciation,
    net_present_value,
    payback_period,
    present_value_ratio,
    rate_of_return_on_investment,
    return_on_investment,
    six_tenths_rule,
    straight_line_depreciation,
)


def test_npv_zero_rate_is_plain_sum():
    cf = [-100, 30, 30, 30, 30]
    assert net_present_value(cf, 0.0) == pytest.approx(sum(cf))


def test_npv_known_value():
    # NPV of [-100, 110] at 10% is exactly 0.
    assert net_present_value([-100, 110], 0.10) == pytest.approx(0.0)


def test_dcfror_recovers_known_rate():
    # The IRR of [-100, 110] is exactly 10%.
    assert discounted_cash_flow_rate_of_return([-100, 110]) == pytest.approx(0.10)


def test_dcfror_makes_npv_zero():
    cf = [-1000, 300, 400, 500, 300]
    irr = discounted_cash_flow_rate_of_return(cf)
    assert net_present_value(cf, irr) == pytest.approx(0.0, abs=1e-6)


def test_dcfror_requires_sign_change():
    with pytest.raises(ValueError):
        discounted_cash_flow_rate_of_return([100, 200, 300])


def test_pvr_greater_than_one_when_npv_positive():
    cf = [-1000, 400, 400, 400, 400]
    rate = 0.10
    assert net_present_value(cf, rate) > 0
    assert present_value_ratio(cf, rate) > 1.0


def test_pvr_equals_one_at_irr():
    # By definition PVR = 1 when discounting at the IRR.
    cf = [-1000, 300, 400, 500, 300]
    irr = discounted_cash_flow_rate_of_return(cf)
    assert present_value_ratio(cf, irr) == pytest.approx(1.0, abs=1e-6)


def test_payback_simple():
    # 100 invested, 25/yr -> pays back at exactly year 4.
    assert payback_period([-100, 25, 25, 25, 25, 25]) == pytest.approx(4.0)


def test_payback_interpolates():
    # Crossover happens partway through a year.
    cf = [-100, 60, 60]  # cumulative: -100, -40, +20 -> 1 + 40/60
    assert payback_period(cf) == pytest.approx(1 + 40 / 60)


def test_payback_none_when_never_recovered():
    assert payback_period([-100, 10, 10]) is None


def test_return_on_investment():
    assert return_on_investment(20, 100) == pytest.approx(0.20)


def test_roroi_average():
    assert rate_of_return_on_investment([10, 20, 30], 100) == pytest.approx(0.20)


def test_cepci_adjust():
    # Doubling the index doubles the cost.
    assert cepci_adjust(100, 400, 800) == pytest.approx(200)


def test_six_tenths_rule():
    # Doubling capacity raises cost by 2**0.6.
    assert six_tenths_rule(100, 1.0, 2.0) == pytest.approx(100 * 2 ** 0.6)


def test_straight_line_depreciation():
    sched = straight_line_depreciation(100, 5, salvage=10)
    assert len(sched) == 5
    assert sum(sched) == pytest.approx(90)
    assert all(d == pytest.approx(18) for d in sched)


def test_macrs_sums_to_basis():
    for period in (3, 5, 7, 10):
        sched = macrs_depreciation(1000, period)
        # MACRS percentages should sum (within rounding) to the full basis.
        assert sum(sched) == pytest.approx(1000, rel=1e-3)


def test_macrs_invalid_period():
    with pytest.raises(ValueError):
        macrs_depreciation(1000, 6)


def test_project_cashflow_builds_consistent_stream():
    proj = ProjectCashFlow(
        fixed_capital=100, working_capital=20, revenue=60,
        manufacturing_cost=25, tax_rate=0.30, project_life=10,
    )
    cf = proj.cash_flows
    # Single construction year: FCI and working capital are spent together
    # in year 0, then 10 operating years follow.
    assert cf[0] == pytest.approx(-(100 + 20))
    assert len(cf) == 1 + 10
    # Final year includes working-capital recovery, so it is the largest.
    assert cf[-1] == max(cf)


def test_project_cashflow_multiyear_construction():
    proj = ProjectCashFlow(
        fixed_capital=100, working_capital=20, revenue=60,
        manufacturing_cost=25, tax_rate=0.30, project_life=5,
        construction_years=2,
    )
    cf = proj.cash_flows
    # FCI split over two years; working capital lands in the 2nd build year.
    assert cf[0] == pytest.approx(-50)
    assert cf[1] == pytest.approx(-50 - 20)
    assert len(cf) == 2 + 5


def test_project_summary_keys_and_signs():
    proj = ProjectCashFlow(
        fixed_capital=100, working_capital=20, revenue=60,
        manufacturing_cost=25, tax_rate=0.30, project_life=10,
        discount_rate=0.10,
    )
    summary = proj.summary()
    for key in ("NPV", "PVR", "DCFROR", "ROI",
                "payback_years", "discounted_payback_years"):
        assert key in summary
    # A clearly profitable project should have NPV > 0 and PVR > 1.
    assert summary["NPV"] > 0
    assert summary["PVR"] > 1.0
    assert math.isfinite(summary["DCFROR"])


def test_project_invalid_tax_rate():
    with pytest.raises(ValueError):
        ProjectCashFlow(
            fixed_capital=100, working_capital=20, revenue=60,
            manufacturing_cost=25, tax_rate=1.5, project_life=10,
        )
