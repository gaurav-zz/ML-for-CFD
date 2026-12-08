"""Synthetic budget and sectional scaling checks; run computational tests on cloud."""

from copy import deepcopy

import numpy as np
import pytest

from src.training import screening_budgets as budgets


@pytest.fixture
def profile():
    return {"budgets": {"Cl": {"absolute_floor": .05, "relative_fraction": .05},
                        "Cd": {"absolute_floor": .0001, "relative_fraction": .10},
                        "Cm": {"absolute_floor": .005, "relative_fraction": .05}}}


def test_hybrid_floors_and_relative_terms_use_reference_not_prediction(profile):
    reference = np.array([[0., .0005, 0.], [2., .01, -.2]])
    prediction = np.array([[.01, .00055, .001], [20., .1, -2.]])
    result = budgets.evaluate(prediction, reference, profile)
    np.testing.assert_allclose(result["limits"], [[.05, .0001, .005], [.1, .001, .01]])
    assert result["joint_pass"].tolist() == [True, False]


def test_joint_pass_requires_every_coefficient_and_invalid_predictions_remain_failures(profile):
    reference = np.tile([.5, .01, -.05], (4, 1))
    prediction = reference.copy()
    prediction[1, 2] -= .006
    prediction[2, 1] = -.01
    prediction[3, 0] = np.nan
    result = budgets.evaluate(prediction, reference, profile)
    assert result["joint_pass"].tolist() == [True, False, False, False]
    assert result["valid_prediction"].tolist() == [True, True, False, False]
    assert len(result["normalized_errors"]) == 4


def test_exact_budget_boundary_and_sensitivity(profile):
    reference = np.array([[0., .01, 0.]])
    prediction = np.array([[.05, .01, .005]])
    assert budgets.evaluate(prediction, reference, profile)["joint_pass"].item()
    assert not budgets.evaluate(prediction, reference, profile, multiplier=.5)["joint_pass"].item()
    assert budgets.evaluate(prediction, reference, profile, multiplier=2.)["joint_pass"].item()


def test_nonzero_reference_boundary_roundoff_does_not_materially_widen_budget(profile):
    reference = np.array([[.5, .001, -.05]])
    prediction = np.array([[.55, .0011, -.045]])
    result = budgets.evaluate(prediction, reference, profile)
    assert result["joint_pass"].item()
    assert (result["boundary_roundoff_allowance"] < 1e-14).all()
    prediction[0, 1] += 1e-12
    assert not budgets.evaluate(prediction, reference, profile)["joint_pass"].item()


def test_invalid_low_drag_predictions_cannot_appear_successful_in_error_graphs(profile):
    result = budgets.evaluate([[.5, 0., -.05]], [[.5, .00005, -.05]], profile)
    assert not result["joint_pass"].item() and np.isinf(result["normalized_errors"]).all()


def test_large_integer_validation_is_consistent(profile):
    with pytest.raises(ValueError):
        budgets.evaluate([[.5, .01, -.05]], [[.5, .01, -.05]], profile, multiplier=10**400)
    bad = context()
    bad["speed_m_s"] = 10**400
    with pytest.raises(ValueError):
        budgets.sectional_coefficient_caps(bad)
    with pytest.raises(ValueError):
        budgets.sectional_coefficient_caps({**context(), "speed_m_s": 1e200})
    bad = context()
    bad["max_lift_error_N_per_m"] = 10**400
    with pytest.raises(ValueError):
        budgets.sectional_coefficient_caps(bad)
    assert np.isfinite(budgets.sectional_coefficient_caps({**context(), "max_lift_error_N_per_m": 2**100})).all()


def context(chord=.2):
    return {"mode": "section_2d_per_unit_span", "rho_kg_m3": 1.225, "speed_m_s": 10., "chord_m": chord,
            "max_lift_error_N_per_m": .1, "max_drag_error_N_per_m": .001, "max_moment_error_N_m_per_m": .001}


def test_load_caps_tighten_budgets_and_chord_scaling_is_explicit(profile):
    first = budgets.sectional_coefficient_caps(context())
    second = budgets.sectional_coefficient_caps(context(.4))
    np.testing.assert_allclose(second, first/[2, 2, 4])
    reference = np.array([[.5, .01, -.05]])
    tightened = budgets.evaluate(reference, reference, profile, context=context())
    default = budgets.evaluate(reference, reference, profile)
    assert (tightened["limits"] < default["limits"]).all()
    np.testing.assert_allclose(tightened["limits"][0], first)


@pytest.mark.parametrize("change", ["wing", "negative", "missing", "unknown", "zero_cap", "nonfinite"])
def test_incomplete_or_unsupported_load_context_is_not_guessed(change):
    value = context()
    if change == "wing":
        value["mode"] = "finite_wing"
    elif change == "negative":
        value["chord_m"] = -1.
    elif change == "missing":
        del value["rho_kg_m3"]
    elif change == "unknown":
        value["area_m2"] = 10.
    elif change == "zero_cap":
        value["max_drag_error_N_per_m"] = 0.
    else:
        value["speed_m_s"] = np.inf
    with pytest.raises(ValueError):
        budgets.sectional_coefficient_caps(value)


@pytest.mark.parametrize("value", [np.nan, np.inf, -1., True])
def test_invalid_budget_is_not_silently_clipped(profile, value):
    changed = deepcopy(profile)
    changed["budgets"]["Cl"]["absolute_floor"] = value
    with pytest.raises(ValueError):
        budgets.evaluate([[.5, .01, -.05]], [[.5, .01, -.05]], changed)


@pytest.mark.parametrize("reference", [[[.5, 0., -.05]], [[np.nan, .01, -.05]]])
def test_bad_references_are_not_dropped_or_used_to_inflate_pass_rate(profile, reference):
    with pytest.raises(ValueError):
        budgets.evaluate([[.5, .01, -.05]], reference, profile)


def test_small_pilot_is_not_95_95_certification():
    assert budgets.zero_failure_lower_bound(10) == pytest.approx(.7411344491)
    assert budgets.zero_failure_lower_bound(20) == pytest.approx(.8608916593)
    assert budgets.zero_failure_lower_bound(58) < .95
    assert budgets.zero_failure_lower_bound(59) >= .95
    with pytest.raises(ValueError):
        budgets.zero_failure_lower_bound(0)
