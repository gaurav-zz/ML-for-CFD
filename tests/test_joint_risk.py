"""Synthetic tests for research-only joint gate mechanics; execute on cloud CPU."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.training import conditional_risk as cr
from src.training import joint_risk as joint
from src.training import screening_budgets as budgets


@pytest.fixture
def protocol():
    return json.loads((Path(__file__).parents[1]/"configs/joint_risk_audit_v1.json").read_text())


@pytest.fixture
def profile():
    return {"budgets": {"Cl": {"absolute_floor": .05, "relative_fraction": .05},
                        "Cd": {"absolute_floor": .0001, "relative_fraction": .1},
                        "Cm": {"absolute_floor": .005, "relative_fraction": .05}}}


def features(n):
    return pd.DataFrame(np.zeros((n, len(joint.FEATURE_NAMES))), columns=joint.FEATURE_NAMES)


def test_unknown_references_and_numeric_failures_never_become_safe_labels(profile):
    predicted = np.array([[.5, .01, -.05], [.5, .01, -.05], [.5, .01, -.05], [.5, -.01, -.05]])
    actual = predicted.copy()
    actual[1, 2] = np.nan
    actual[3, 1] = .01
    result = joint.outcomes(predicted, actual, np.array([False, False, True, False]), profile)
    assert result["reference_known"].tolist() == [True, False, True, True]
    assert result["joint_failed"].tolist() == [False, True, True, True]
    assert np.isinf(result["normalized_errors"][1:]).all()


def test_geometry_balance_uses_known_numerically_eligible_fit_rows(protocol, monkeypatch):
    observed = {}

    class Fake:
        def __init__(self, **params):
            observed["parameters"] = params

        def fit(self, x, y, sample_weight):
            observed["x"], observed["y"], observed["weight"] = x, y, sample_weight
            self.classes_ = np.array([0, 1])

        def predict_proba(self, x):
            return np.tile([.8, .2], (len(x), 1))

    monkeypatch.setattr(joint, "HistGradientBoostingClassifier", Fake)
    bundle = joint.fit_risk(features(6), np.array([False, True, True, False, True, False]),
        np.array([False, False, False, False, True, False]), np.array([True, True, True, True, True, False]),
        np.array(["a", "a", "a", "b", "c", "d"]), 0, protocol)
    assert len(observed["x"]) == 4
    np.testing.assert_allclose(observed["weight"], [2/3, 2/3, 2/3, 2])
    assert observed["parameters"]["early_stopping"] is False
    assert bundle["metadata"]["fit_geometries"] == 2 and bundle["metadata"]["unknown_reference_rows"] == 1
    score, outside = joint.score(bundle, features(2), protocol["budget_profile_sha256"])
    np.testing.assert_allclose(score, [.2, .2])
    assert not outside.any()
    changed = features(1)
    changed.iloc[0, 0] = 1.
    assert joint.score(bundle, changed, protocol["budget_profile_sha256"])[1].item()
    with pytest.raises(ValueError, match="original frozen target budget"):
        joint.score(bundle, features(2), "changed-profile")


def test_single_class_fit_is_an_explicit_unqualified_constant(protocol, monkeypatch):
    monkeypatch.setattr(joint, "HistGradientBoostingClassifier", lambda **kw: pytest.fail("Single-class estimator fit"))
    bundle = joint.fit_risk(features(2), np.zeros(2, bool), np.zeros(2, bool), np.ones(2, bool),
                            np.array(["a", "b"]), 1, protocol)
    assert bundle["model"] is None and bundle["constant"] == 0 and not bundle["metadata"]["classifier_fitted"]
    assert not bundle["metadata"]["qualified_confidence"]


def test_no_known_labels_cannot_supply_a_safe_score(protocol):
    bundle = joint.fit_risk(features(2), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, bool),
                            np.array(["a", "b"]), 0, protocol)
    score, outside = joint.score(bundle, features(2), protocol["budget_profile_sha256"])
    assert (score == 1).all() and outside.all()


def test_geometry_metrics_exclude_fully_referred_cases_from_success_denominator():
    failed = np.array([True, False, True, False])
    ids = np.array(["a", "a", "b", "c"])
    retained = np.array([False, True, False, False])
    result = joint.metrics(failed, ids, retained)
    assert result["retained_geometries"] == result["safe_retained_geometries"] == 1
    assert result["unsafe_retained_geometries"] == 0 and result["referred_rows"] == 3
    assert result["geometry_success_lower_bound_95_iid_assumption"] == pytest.approx(.05)
    empty = joint.metrics(failed, ids, np.zeros(4, bool))
    assert empty["geometry_success_lower_bound_95_iid_assumption"] is None
    assert empty["retained_row_joint_failure_fraction"] is None


def test_geometry_binomial_endpoints_and_calibration_sample_limit():
    assert joint.geometry_lower_bound(0, 3) == 0.
    assert joint.geometry_lower_bound(0, 0) is None
    assert joint.geometry_lower_bound(20, 20) == pytest.approx(budgets.zero_failure_lower_bound(20))
    assert joint.geometry_lower_bound(47, 47) < .95
    with pytest.raises(ValueError):
        joint.geometry_lower_bound(2, 1)


def test_row_risk_cap_alone_cannot_certify_many_bad_geometry_clusters(protocol):
    small = deepcopy(protocol)
    small["calibration"]["minimum_accepted_geometries"] = 2
    values = np.r_[np.full(20, .1), np.full(20, .2)]
    failed = np.zeros(40, bool)
    failed[0] = True
    ids = np.array(["a"]*20+["b"]*20)
    policy, candidates = joint.select_threshold(values, np.zeros(40, bool), failed, ids, small, outside=np.zeros(40, bool))
    assert policy["threshold"] is None
    wide = [r for r in candidates if r["retained_rows"] == 40]
    assert wide and all(r["retained_row_joint_failure_fraction"] == .025 for r in wide)
    assert all(r["retained_geometry_any_failure_fraction"] == .5 and not r["eligible"] for r in wide)


def test_threshold_selection_uses_fixed_quantiles_ties_and_no_audit_inputs(protocol):
    small = deepcopy(protocol)
    small["calibration"]["minimum_accepted_geometries"] = 2
    values = np.arange(30)/30
    failed = np.arange(30) >= 10
    ids = np.array([f"g{i}" for i in range(30)])
    policy, candidates = joint.select_threshold(values, np.zeros(30, bool), failed, ids, small, outside=np.zeros(30, bool))
    assert len(candidates) == 21 and sum(r["selected"] for r in candidates) == 1
    mask = joint.apply_policy(policy, values, np.zeros(30, bool), protocol["budget_profile_sha256"], outside=np.zeros(30, bool))
    assert mask.sum() == 9 and not (mask & failed).any()
    assert not policy["qualified_confidence"] and policy["strict_policy_status"] == "refer_all_unqualified"
    tied = np.zeros(30)
    all_safe = np.zeros(30, bool)
    tied_policy, tied_grid = joint.select_threshold(tied, all_safe, all_safe, ids, small, outside=all_safe)
    assert tied_policy["quantile"] == 0 and joint.apply_policy(tied_policy, tied, all_safe, protocol["budget_profile_sha256"], outside=all_safe).all()
    assert sum(r["selected"] for r in tied_grid) == 1


def test_unknown_audit_truth_changes_metrics_not_runtime_decisions(profile, protocol):
    policy = {"threshold": .5, "budget_profile_sha256": protocol["budget_profile_sha256"]}
    values = np.array([.2, .3])
    hard = np.zeros(2, bool)
    retained = joint.apply_policy(policy, values, hard, protocol["budget_profile_sha256"], outside=hard)
    actual = np.array([[.5, .01, -.05], [.5, .01, np.nan]])
    result = joint.outcomes(np.array([[.5, .01, -.05]]*2), actual, hard, profile)
    measured = joint.metrics(result["joint_failed"], np.array(["a", "b"]), retained)
    assert measured["unsafe_retained_rows"] == 1
    assert joint.apply_policy(policy, values, hard, protocol["budget_profile_sha256"], outside=hard).tolist() == retained.tolist()
    with pytest.raises(ValueError, match="original frozen target budget"):
        joint.apply_policy(policy, values, hard, "changed-profile", outside=hard)


def test_feature_builder_ignores_truth_columns_and_checks_spreads():
    frame = pd.DataFrame({"geometry_id": ["a", "b"], "Alpha": [4., 5.], "Re": [200000., 200000.], "Ncrit": [9., 9.]})
    geometry = pd.DataFrame({"geometry_id": ["a", "b"], **{name: [0., 0.] for name in cr.descriptors.DESCRIPTOR_NAMES}})
    support = pd.DataFrame({"geometry_id": ["a", "b"], joint.ra.DISTANCE: [0., 0.], joint.ra.OUTSIDE: [0., 0.]})
    prediction = np.array([[.5, .01, -.05]]*2)
    spread = np.zeros((2, 2))
    before = joint.build_features(frame, geometry, prediction, np.zeros(2), support, spread, hard=np.zeros(2, bool))
    frame["actual_Cl"], frame["joint_failed"] = np.inf, True
    after = joint.build_features(frame, geometry, prediction, np.zeros(2), support, spread, hard=np.zeros(2, bool))
    pd.testing.assert_frame_equal(before, after)
    assert tuple(before.columns) == joint.FEATURE_NAMES and "geometry_id" not in before
    with pytest.raises(ValueError):
        joint.build_features(frame, geometry, prediction, np.zeros(2), support, -np.ones((2, 2)), hard=np.zeros(2, bool))


def test_hard_numeric_rows_keep_safe_placeholders_and_are_excluded_from_fit(protocol):
    frame = pd.DataFrame({"geometry_id": ["a", "b"], "Alpha": [5., 5.], "Re": [200000., 200000.], "Ncrit": [9., 9.]})
    geometry = pd.DataFrame({"geometry_id": ["a", "b"], **{name: [0., np.nan] for name in cr.descriptors.DESCRIPTOR_NAMES}})
    support = pd.DataFrame({"geometry_id": ["a", "b"], joint.ra.DISTANCE: [0., np.nan], joint.ra.OUTSIDE: [0., np.nan]})
    hard = np.array([False, True])
    built = joint.build_features(frame, geometry, np.array([[.5, .01, -.05], [np.nan, 0., np.inf]]),
        np.array([0., np.nan]), support, np.array([[0., 0.], [np.nan, np.inf]]), hard=hard)
    assert np.isfinite(built.to_numpy()).all() and (built.iloc[1] == 0).all()
    bundle = joint.fit_risk(built, np.array([False, True]), hard, np.ones(2, bool), np.array(["a", "b"]), 0, protocol)
    assert bundle["metadata"]["fit_rows"] == 1 and bundle["model"] is None
    direct = features(2)
    direct.iloc[1, 0] = np.nan
    bundle = joint.fit_risk(direct, np.array([False, True]), hard, np.ones(2, bool), np.array(["a", "b"]), 0, protocol)
    values, outside = joint.score(bundle, direct, protocol["budget_profile_sha256"])
    assert values[1] == 1 and outside[1]


def test_outside_range_is_mandatory_for_both_gate_methods(protocol):
    bundle = joint.fit_risk(features(2), np.zeros(2, bool), np.zeros(2, bool), np.ones(2, bool),
        np.array(["a", "b"]), 0, protocol)
    changed = features(1)
    changed.iloc[0, 0] = 1.
    values, outside = joint.score(bundle, changed, protocol["budget_profile_sha256"])
    assert values[0] == 0 and outside[0]
    policy = {"threshold": 0., "budget_profile_sha256": protocol["budget_profile_sha256"]}
    for score in (values, np.zeros(1)):
        assert not joint.apply_policy(policy, score, np.zeros(1, bool), protocol["budget_profile_sha256"], outside=outside).any()
    with pytest.raises(TypeError):
        joint.apply_policy(policy, values, np.zeros(1, bool), protocol["budget_profile_sha256"])


def test_nonfinite_or_negative_scores_are_referred_not_accepted(protocol):
    values = np.array([np.nan, np.inf, -.1, .1])
    hard = np.zeros(4, bool)
    policy = {"threshold": .2, "budget_profile_sha256": protocol["budget_profile_sha256"]}
    retained = joint.apply_policy(policy, values, hard, protocol["budget_profile_sha256"], outside=hard)
    assert retained.tolist() == [False, False, False, True]


def test_condition_bound_threshold_cannot_be_applied_to_other_source_queries(protocol):
    policy = {"threshold": .5, "budget_profile_sha256": protocol["budget_profile_sha256"],
              "condition": {"Alpha": 5., "Re": 200000., "Ncrit": 9.}}
    values = np.zeros(4)
    hard = np.zeros(4, bool)
    conditions = pd.DataFrame({"Alpha": [5., 5.00000001, 5., np.nan],
                               "Re": [200000., 200000., 200000.00001, 200000.], "Ncrit": [9., 9., 9., 9.]})
    retained = joint.apply_policy(policy, values, hard, protocol["budget_profile_sha256"],
                                  outside=hard, conditions=conditions)
    assert retained.tolist() == [True, False, False, False]
    nullable = pd.DataFrame({"Alpha": pd.array([5., pd.NA, 5., 5.], dtype="Float64"),
                            "Re": pd.array([200000, 200000, pd.NA, 200000], dtype="Int64"),
                            "Ncrit": pd.array([9, 9, 9, pd.NA], dtype="Int64")})
    assert joint.apply_policy(policy, values, hard, protocol["budget_profile_sha256"],
                              outside=hard, conditions=nullable).tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="explicit aligned source conditions"):
        joint.apply_policy(policy, values, hard, protocol["budget_profile_sha256"], outside=hard)


def test_diagnosis_preserves_failures_unknowns_and_signed_moment_bias(profile):
    frame = pd.DataFrame({"geometry_id": ["a", "a", "b"], "Alpha": [-10., 5., 11.], "Re": [100000., 200000., 500000.], "Ncrit": [9., 9., 9.]})
    actual = np.array([[.5, .01, -.05], [.5, .01, -.05], [.5, .01, np.nan]])
    prediction = np.array([[.5, .01, -.04], [.7, .01, -.05], [.5, .01, -.05]])
    detail, combinations, regions, geometries = joint.diagnosis(frame, prediction, actual, np.zeros(3, bool), profile)
    assert len(detail) == 3 and combinations.n_rows.sum() == regions.n_rows.sum() == 3
    assert detail.failure_pattern.tolist() == ["Cm", "Cl", "reference_unknown"]
    assert detail.alpha_band.tolist() == ["alpha_le_minus10", "alpha_0_to_10", "alpha_gt_10"]
    assert geometries.loc[geometries.geometry_id.eq("a"), "Cm_mean_signed_residual"].item() == pytest.approx(.005)
