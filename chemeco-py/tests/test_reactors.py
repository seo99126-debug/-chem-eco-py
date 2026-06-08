"""Tests for chemeco.reactors."""

import math

import numpy as np
import pytest

from chemeco.reactors import CSTR, PFR, arrhenius, compare_reactors


def test_arrhenius_basic():
    # At Ea = 0 the rate constant equals the pre-exponential factor.
    assert arrhenius(1.0e3, 0.0, 300.0) == pytest.approx(1.0e3)
    # Higher temperature gives a larger rate constant.
    k_low = arrhenius(1.0e10, 80_000.0, 300.0)
    k_high = arrhenius(1.0e10, 80_000.0, 350.0)
    assert k_high > k_low


def test_arrhenius_invalid_temperature():
    with pytest.raises(ValueError):
        arrhenius(1.0, 1.0, -10.0)


def test_cstr_first_order_analytic():
    # tau = X / (k * (1 - X)) for a first-order reaction.
    k, X = 0.5, 0.8
    cstr = CSTR(k=k, order=1)
    expected = X / (k * (1 - X))
    assert cstr.space_time(C_A0=2.0, X=X) == pytest.approx(expected)


def test_pfr_first_order_analytic():
    # tau = -ln(1 - X) / k for a first-order reaction.
    k, X = 0.5, 0.8
    pfr = PFR(k=k, order=1)
    expected = -math.log(1 - X) / k
    assert pfr.space_time(C_A0=2.0, X=X) == pytest.approx(expected)


def test_pfr_second_order_analytic():
    # tau = X / (k * C_A0 * (1 - X)) for a second-order reaction.
    k, C_A0, X = 0.1, 3.0, 0.7
    pfr = PFR(k=k, order=2)
    expected = X / (k * C_A0 * (1 - X))
    assert pfr.space_time(C_A0=C_A0, X=X) == pytest.approx(expected)


def test_pfr_numerical_matches_analytic_for_custom_rate():
    # A custom first-order rate law must match the analytic PFR result.
    k, C_A0, X = 0.5, 2.0, 0.6
    pfr_custom = PFR(rate_law=lambda C: k * C)
    pfr_builtin = PFR(k=k, order=1)
    assert pfr_custom.space_time(C_A0, X) == pytest.approx(
        pfr_builtin.space_time(C_A0, X), rel=1e-5
    )


def test_cstr_volume_scales_with_feed():
    cstr = CSTR(k=0.5, order=1)
    v1 = cstr.volume(F_A0=1.0, C_A0=2.0, X=0.5)
    v2 = cstr.volume(F_A0=2.0, C_A0=2.0, X=0.5)
    assert v2 == pytest.approx(2 * v1)


def test_pfr_smaller_than_cstr_for_positive_order():
    # For positive-order kinetics a PFR needs less volume than a CSTR.
    out = compare_reactors(k=0.5, C_A0=2.0, X=0.8, order=1)
    assert out["pfr_volume"] < out["cstr_volume"]
    assert out["volume_ratio_cstr_over_pfr"] > 1.0


def test_zero_order_cstr_equals_pfr():
    # For a zero-order reaction CSTR and PFR volumes are identical.
    out = compare_reactors(k=0.3, C_A0=2.0, X=0.5, order=0)
    assert out["cstr_volume"] == pytest.approx(out["pfr_volume"])


@pytest.mark.parametrize("X", [0.0, 1.0, -0.1, 1.5])
def test_invalid_conversion_raises(X):
    with pytest.raises(ValueError):
        CSTR(k=0.5).space_time(C_A0=2.0, X=X)
