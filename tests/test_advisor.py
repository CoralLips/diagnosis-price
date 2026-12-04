import math
import pytest

from diagnosis_price import CalibrationError, recommend_diagnosis, thresholds


PARAMETERS = dict(a=.40, b_rev=.24, eta=.06, r=.60, drift=.80)
MEASUREMENTS = dict(a=.40, b_rev=.24, fallback_premium=.06, accuracy=.80, drift=.80)


def decision(k, **overrides):
    return recommend_diagnosis(cost=k, **(MEASUREMENTS | overrides))


def test_canonical_geometry_and_prices():
    t = thresholds(**PARAMETERS)
    assert t.k_high == pytest.approx(.180, abs=1e-14)
    assert t.k_low_iid == pytest.approx(.0192, abs=1e-14)
    assert t.mix_fraction == pytest.approx(5/12, abs=1e-14)
    assert t.k_low_iid == t.k_low_two


def test_endpoint_mode_accepts_a_nonzero_calibration_origin():
    t = thresholds(a=.4, b_rev=.24, eta=.06, r=.6)
    assert abs(t.mix_fraction - thresholds(**PARAMETERS).mix_fraction) < 1e-12
    assert t.k_high == thresholds(**PARAMETERS).k_high
    with pytest.raises(CalibrationError, match="zero-origin drift requires"):
        thresholds(**(PARAMETERS | {"drift":.68}))


@pytest.mark.parametrize("rho, expected", [
    (0, .0192), (.25,.0144), (.50,.00960), (.8,.00384), (1.,0.),
    (-.25,.0240),   # lower feasible correlation for marginal error .20
])
def test_pair_prices_follow_the_conditional_disagreement_probability(rho, expected):
    t = thresholds(**PARAMETERS, rho_err=rho)
    assert abs(t.k_low_two-expected) < 1e-12
    assert abs(t.k_high-.18) < 1e-12


@pytest.mark.parametrize("overrides, message", [
    ({"a":.24}, "a > b_rev"), ({"b_rev":.06}, "a > b_rev"),
    ({"eta":0.0}, "a > b_rev"), ({"b_rev":.5}, "a > b_rev"),
    ({"r":0.0}, "strictly between"), ({"r":1.0}, "strictly between"),
    ({"drift":.625}, "1/"), ({"drift":1.0}, "1/"), ({"drift":.64}, "zero-origin drift requires"),
    ({"rho_err":-.30}, "infeasible"), ({"rho_err":1.01}, "at most"),
    ({"eta":math.nan}, "finite"), ({"r":math.inf}, "finite"), ({"r":True}, "finite"),
    ({"eta":.23}, "no open IID middle"), ({"eta":.18,"rho_err":-.25}, "no open two-read middle"),
    ({"drift":None,"b_rev":.1}, "high-reversal regime"),
])
def test_outside_open_regime_reports_the_missing_condition(overrides, message):
    with pytest.raises(CalibrationError, match=message):
        thresholds(**(PARAMETERS | overrides))


def test_equivariant_utility_units():
    s = 155.
    base = thresholds(**PARAMETERS)
    t = thresholds(a=.4*s, b_rev=.24*s, eta=.06*s, r=.6, drift=.8)
    assert abs(t.k_high-s*base.k_high) < 1e-12
    assert abs(t.k_low_two-s*base.k_low_two) < 1e-12
    assert abs(t.mix_fraction-base.mix_fraction) < 1e-12


def test_middle_randomized_purchase():
    result = decision(.045, iid=True, max_questions=None)
    assert (result.regime, result.scope, result.guarantee) == ("sample_once","conditional_iid","optimal")
    assert abs(result.purchase_fraction - 5/12) < 1e-12
    assert result.reason_zh and result.reason_en


def test_reversed_endpoint_can_be_inferred_when_origin_is_specified():
    assert decision(.045, iid=True, b_rev=None) == decision(.045, iid=True)


@pytest.mark.parametrize("budget,expected", [(2,"optimal"), (3,"beats_best_one"), (None,"beats_best_one")])
def test_lower_boundary_only_proves_witness_without_hard_cap(budget, expected):
    result = decision(.010, iid=True, max_questions=budget)
    assert result.regime == "ask_twice_on_agreement"
    assert result.guarantee == expected
    assert abs(result.purchase_fraction - 5/12) < 1e-12
    assert "fixed fallback" in result.reason_en


def test_positive_dependence_can_reverse_the_comparison():
    assert decision(.010, rho_err=0).regime == "ask_twice_on_agreement"
    assert decision(.010, rho_err=.50).regime == "sample_once"
    assert decision(.001, rho_err=1.0).regime == "sample_once"


@pytest.mark.parametrize("price,expected", [(.180, None),(.0192,5/12)])
def test_positive_boundary_never_promises_unique_root_policy(price,expected):
    result = decision(price, iid=True)
    assert result.regime == "price_tie"
    assert result.guarantee == "tie"
    if expected is None:
        assert result.purchase_fraction is None
    else:
        assert abs(result.purchase_fraction-expected) < 1e-12


def test_free_boundary_reports_nonunique_purchase_fraction():
    result = decision(0, iid=True)
    assert result.regime == "free_reads"
    assert result.purchase_fraction is None


def test_expensive_queries_return_fallback():
    result = decision(.20, iid=True, max_questions=None)
    assert result.regime == "fallback"
    assert result.purchase_fraction == 0.0


@pytest.mark.parametrize("rho", [0.0,.50,1.0])
def test_pair_correlation_alone_does_not_certify_long_tree(rho):
    result = decision(.010, rho_err=rho, max_questions=3)
    assert result.regime == "needs_calibration"
    assert result.k_low_two is not None
    assert result.purchase_fraction is None


def test_one_read_permission_does_not_require_pair_calibration():
    result = decision(.001, max_questions=1)
    assert result.regime == "sample_once"
    assert result.k_low_two is None


def test_zero_read_permission():
    assert decision(.001, max_questions=0).regime == "fallback"


def test_unknown_pair_law_and_missing_endpoint_fail_distinctly():
    no_joint = decision(.010)
    no_endpoint = decision(.010, drift=None, b_rev=None, iid=True)
    assert no_joint.regime == no_endpoint.regime == "needs_calibration"
    assert no_joint.k_high is not None
    assert no_joint.k_low_two is None
    assert no_endpoint.k_high is None


@pytest.mark.parametrize("overrides", [
    {"model_applies":False}, {"iid":True, "rho_err":.3}, {"accuracy":.45},
    {"fallback_premium":None}, {"drift":.60}, {"rho_err":float("nan")},
])
def test_bad_physical_assumptions_return_calibration_action(overrides):
    result = decision(.010, **overrides)
    assert result.regime == "needs_calibration"
    assert result.detail
    assert result.purchase_fraction is None


@pytest.mark.parametrize("price", [-.1,float("inf"),float("nan"),True])
def test_unusable_price_is_input_error(price):
    with pytest.raises(ValueError):
        decision(price, iid=True)


@pytest.mark.parametrize("budget", [-1,1.5,True])
def test_invalid_budget_is_input_error(budget):
    with pytest.raises(ValueError, match="max_questions"):
        decision(.010, max_questions=budget, iid=True)
