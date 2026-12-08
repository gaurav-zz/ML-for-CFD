"""Cloud-first synthetic tests; only the explicitly guarded test fits a real estimator."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.training import conditional_risk as cr
from src.training import referral_calibration as rc
from src.training import reliability_analysis as ra


class FakeClassifier:
    """Picklable, deterministic test double; no sklearn training occurs."""

    def __init__(self, **parameters):
        self.parameters = parameters

    def get_params(self, deep=False):
        return self.parameters.copy()

    def fit(self, x, y):
        self.classes_ = np.array([0, 1])
        self.x_, self.y_ = x.copy(), y.copy()
        self.risks_ = [float(y[x[:, 0] < 0].mean()), float(y[x[:, 0] >= 0].mean())]
        return self

    def predict_proba(self, x):
        risk = np.asarray(self.risks_)[(x[:, 0] >= 0).astype(int)]
        return np.column_stack((1 - risk, risk))


@pytest.fixture(autouse=True)
def fake_estimator(monkeypatch):
    monkeypatch.setattr(cr, "HistGradientBoostingClassifier", FakeClassifier)


@pytest.fixture
def inputs():
    frame = pd.DataFrame({"geometry_id": ["001", "1", "001", "1"], "Alpha": [-30., 30., -90., 90.],
                          "Re": [1e5, 1e6, 1e5, 1e6], "Ncrit": 9., "Cl": 3., "Cd": .02, "Cm": 2.})
    geometry = pd.DataFrame({"geometry_id": ["1", "001"], **{name: [i + .2, i + .1]
                             for i, name in enumerate(cr.descriptors.DESCRIPTOR_NAMES)}})
    prediction = np.tile([.5, .02, -.01], (4, 1))
    support = pd.DataFrame({"geometry_id": frame.geometry_id, ra.DISTANCE: [.1, .2, .1, .2], ra.OUTSIDE: [0, 1, 0, 1]})
    return frame, geometry, prediction, np.full(4, .01), support


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Original-size geometry partitions, two rows each, with only source-array loading mocked."""
    ids = [f"g{i:03}" for i in range(572)]
    train = pd.DataFrame({"geometry_id": np.repeat(ids, 2), "Alpha": [-1., 1.] * 572, "Re": 1e6,
                          "Ncrit": 9., "Cl": .5, "Cd": [.02, .01] * 572, "Cm": -.01})
    source = tmp_path / "source"
    source.mkdir()
    paths = dict(selective_run=source, polars=tmp_path / "polars.csv", geometry=tmp_path / "geometry.csv",
                 split=tmp_path / "split.json", geometry_coverage=tmp_path / "coverage.csv", output_dir=tmp_path / "output")
    holdouts = pd.DataFrame({"geometry_id": ["validation", "test"], "Alpha": 0., "Re": -1., "Ncrit": 9.,
                            "Cl": np.nan, "Cd": -1., "Cm": np.nan})
    pd.concat([train, holdouts], ignore_index=True).to_csv(paths["polars"], index=False)
    groups = {"train": ids, "validation": ["validation"], "test": ["test"]}
    paths["split"].write_text(json.dumps({"split_geometries": groups, "v1_split_rows": {"train": len(train)},
                                        "geometry_counts": {"train": len(ids)}}))
    geometry = pd.DataFrame({"geometry_id": ids, **{name: np.full(572, .01 * (i + 1))
                            for i, name in enumerate(cr.descriptors.DESCRIPTOR_NAMES)}})
    geometry.to_csv(paths["geometry"], index=False)
    folds = np.repeat(np.repeat([0, 1, 2], [191, 191, 190]), 2)
    pd.DataFrame({"geometry_id": ids, "fold_id": folds[::2], ra.DISTANCE: .1, ra.OUTSIDE: 0}).to_csv(paths["geometry_coverage"], index=False)
    monkeypatch.setattr(cr, "COVERAGE_SHA256", ra._digest(paths["geometry_coverage"]))
    manifest = {"study_variant": rc.SOURCE_VARIANT, "source": ra.SOURCE,
        "run_metadata": {"created_at_utc": rc.SOURCE_CREATED_AT, "source_sha256": cr.SOURCE_SHA256,
                         "dataset": {"geometry_sha256": ra._digest(paths["geometry"])}}, "plan": {"fold_plan": {"folds": {}}}}
    for fold in range(3):
        evaluation = sorted(train.loc[folds == fold, "geometry_id"].unique())
        remaining = sorted(set(ids) - set(evaluation))
        parts = {}
        for phase, members in (("evaluation", evaluation), ("stopping", remaining[:38]), ("fit", remaining[38:])):
            frame = train.loc[train.geometry_id.isin(members)]
            parts[phase] = {"geometry_ids": members, "n_rows": len(frame), "row_sha256": ra._row_hash(frame)}
        manifest["plan"]["fold_plan"]["folds"][str(fold)] = {"partitions": parts}
    (source / "fold_study.json").write_text(json.dumps(manifest))
    record = {"prediction": np.tile([.5, .02, -.01], (len(train), 1)), "raw": np.full(len(train), .01),
              "hard": np.zeros(len(train), bool), "array_fingerprints": {}, "trial_configs": {}}
    def load_run(directory, loaded, polars_sha256, mode):
        assert directory == source and mode == "selective_scaling"
        assert polars_sha256 == ra._digest(paths["polars"])
        assert set(loaded.geometry_id) == set(ids) and len(loaded) == 1144
        return {rc.CONFIGURATION: record}, folds, {"source_sha256": cr.SOURCE_SHA256}
    monkeypatch.setattr(ra, "load_run", load_run)
    return paths, train, folds, manifest, groups, record


def test_feature_schema_transforms_join_order_and_truth_independence(inputs):
    frame, geometry, prediction, raw, support = inputs
    before = cr.build_features(*inputs)
    assert tuple(before.columns) == cr.FEATURE_NAMES and len(before.columns) == 19
    assert not set(["geometry_id", "row_id", *ra.TARGETS, "relative_error"]) & set(before.columns)
    np.testing.assert_allclose(before.alpha_sin, [-.5, .5, -1., 1.])
    np.testing.assert_allclose(before.log_Re, np.log(frame.Re))
    np.testing.assert_allclose(before.predicted_log_Cd, np.log(prediction[:, 1]))
    np.testing.assert_allclose(before.max_thickness, [.1, .2, .1, .2])
    frame[ra.TARGETS] = np.nan
    geometry["true_Cd"] = [np.inf, np.nan]
    pd.testing.assert_frame_equal(before, cr.build_features(frame, geometry, prediction, raw, support))
    reversed_rows = np.arange(4)[::-1]
    after = cr.build_features(frame.iloc[reversed_rows], geometry.iloc[::-1], prediction[reversed_rows],
                              raw[reversed_rows], support.iloc[reversed_rows])
    pd.testing.assert_frame_equal(before.iloc[::-1].reset_index(drop=True), after)


@pytest.mark.parametrize("bad", ["missing_geometry", "duplicate_geometry", "missing_descriptor", "nan_descriptor",
    "missing_id", "blank_id", "numeric_id", "duplicate_row", "support_alignment", "alpha_nan", "Re_zero",
    "Re_negative", "Ncrit_inf", "predicted_Cd_zero", "predicted_Cm_nan", "raw_negative", "distance_inf", "outside_fraction"])
def test_feature_invalids_rejected(inputs, bad):
    frame, geometry, prediction, raw, support = inputs
    if bad == "missing_geometry":
        geometry = geometry.iloc[:1]
    elif bad == "duplicate_geometry":
        geometry = pd.concat([geometry, geometry.iloc[:1]])
    elif bad == "missing_descriptor":
        geometry = geometry.drop(columns="area")
    elif bad == "nan_descriptor":
        geometry.loc[0, "area"] = np.nan
    elif bad in ("missing_id", "blank_id", "numeric_id"):
        frame["geometry_id"] = frame.geometry_id.astype(object)
        frame.loc[0, "geometry_id"] = {"missing_id": None, "blank_id": " ", "numeric_id": 1}[bad]
    elif bad == "duplicate_row":
        frame.iloc[1] = frame.iloc[0]
    elif bad == "support_alignment":
        support = support.iloc[::-1]
    elif bad == "alpha_nan":
        frame.loc[0, "Alpha"] = np.nan
    elif bad.startswith("Re_"):
        frame.loc[0, "Re"] = 0 if bad == "Re_zero" else -1
    elif bad == "Ncrit_inf":
        frame.loc[0, "Ncrit"] = np.inf
    elif bad == "predicted_Cd_zero":
        prediction[0, 1] = 0
    elif bad == "predicted_Cm_nan":
        prediction[0, 2] = np.nan
    elif bad == "raw_negative":
        raw[0] = -1
    elif bad == "distance_inf":
        support.loc[0, ra.DISTANCE] = np.inf
    else:
        support[ra.OUTSIDE] = .5
    with pytest.raises(ValueError):
        cr.build_features(frame, geometry, prediction, raw, support)


def test_partition_exact_prior_audit_and_geometry_disjointness(study):
    _, train, folds, manifest, groups, _ = study
    plan = manifest["plan"]["fold_plan"]["folds"]
    old_rows, old = rc.partition_geometries(train, folds, plan, groups)
    rows, identities = cr.partition_geometries(train, folds, plan, groups)
    pd.testing.assert_frame_equal(old_rows.loc[old_rows.partition == "audit"], rows.loc[rows.partition == "audit"])
    assert rows.groupby("geometry_id").partition.nunique().eq(1).all()
    assert list(rows.canonical_train_position) == list(range(len(train)))
    for fold in range(3):
        identity = identities[str(fold)]
        assert identity["audit"] == old[str(fold)]["audit"]
        assert identity["risk_fit"]["geometry_ids"] == old[str(fold)]["calibration"]["geometry_ids"][:48]
        assert identity["threshold_calibration"]["geometry_ids"] == old[str(fold)]["calibration"]["geometry_ids"][48:]
        parts = [set(identity[name]["geometry_ids"]) for name in ("risk_fit", "threshold_calibration", "audit")]
        assert [len(part) for part in parts] == [48, 47, 96 if fold < 2 else 95]
        forbidden = set(groups["validation"] + groups["test"])
        forbidden.update(plan[str(fold)]["partitions"]["fit"]["geometry_ids"])
        forbidden.update(plan[str(fold)]["partitions"]["stopping"]["geometry_ids"])
        assert all(not part & forbidden for part in parts)
    for spec in plan.values():
        spec["partitions"]["evaluation"]["geometry_ids"].reverse()
    pd.testing.assert_frame_equal(rows, cr.partition_geometries(train, folds, plan, groups)[0])


@pytest.mark.parametrize("bad", ["holdout", "fit", "stopping", "fold_row", "missing_row"])
def test_partition_overlap_alignment_and_missing_rejected(study, bad):
    _, train, folds, manifest, groups, _ = study
    plan = manifest["plan"]["fold_plan"]["folds"]
    if bad == "holdout":
        groups["test"].append(train.geometry_id.iloc[0])
    elif bad in ("fit", "stopping"):
        plan["0"]["partitions"][bad]["geometry_ids"][0] = train.geometry_id.iloc[0]
    elif bad == "fold_row":
        folds[0] = 1
    else:
        train, folds = train.iloc[2:], folds[2:]
    with pytest.raises(ValueError):
        cr.partition_geometries(train, folds, plan, groups)


@pytest.mark.parametrize("target", [0, 1])
def test_single_class_fallback_no_classifier_fit(inputs, monkeypatch, target):
    features = cr.build_features(*inputs)
    def forbidden(**kwargs):
        pytest.fail("Single-class fallback must not instantiate or fit a classifier")
    monkeypatch.setattr(cr, "HistGradientBoostingClassifier", forbidden)
    bundle = cr.fit_risk(features, np.full(4, target), np.zeros(4, bool), ["a", "b", "a", "b"], 0, .1)
    assert bundle["metadata"]["status"] == "constant_single_class" and bundle["model"] is None
    assert bundle["metadata"]["class_counts"] == {"0": 4 * (1 - target), "1": 4 * target}
    np.testing.assert_array_equal(cr.predict_risk(bundle, features)[0], np.full(4, target))


@pytest.mark.parametrize("n", [0, 4])
def test_empty_eligible_fallback_conservative_and_unavailable_policy(inputs, n):
    features = cr.build_features(*inputs).iloc[:n]
    bundle = cr.fit_risk(features, np.zeros(n), np.ones(n, bool), ["a"] * n, 0, .1)
    assert bundle["metadata"]["status"] == "no_eligible_fit_rows" and not bundle["metadata"]["classifier_fitted"]
    assert bundle["constant"] == 1 and bundle["feature_min"] is None and bundle["metadata"]["fit_rows"] == 0
    with pytest.warns(RuntimeWarning, match="extrapolation"):
        score, outside = cr.predict_risk(bundle, cr.build_features(*inputs))
    assert (score == 1).all() and outside.all()
    policy = {"method": cr.LEARNED, "threshold": 1., "risk_model_status": "no_eligible_fit_rows"}
    assert not cr.apply_policy(policy, score, score, score, np.zeros(4, bool), {}).any()


def test_fixed_fit_parameters_row_weighting_hard_exclusion_and_roundtrip(inputs, tmp_path):
    features = cr.build_features(*inputs)
    bundle = cr.fit_risk(features, [0., .4, 0., .4], np.array([False, False, False, True]), ["a", "b", "a", "b"], 2, .2)
    model, meta = bundle["model"], bundle["metadata"]
    assert model.get_params() == {**cr.MODEL_PARAMS, "random_state": 20261107}
    np.testing.assert_array_equal(model.x_, features.iloc[:3].to_numpy())
    np.testing.assert_array_equal(model.y_, [0, 1, 0])
    assert meta["fit_rows"] == 3 and meta["fit_geometries"] == 2 and meta["excluded_hard_rows"] == 1
    assert meta["class_counts"] == {"0": 2, "1": 1} and meta["prevalence"] == pytest.approx(1 / 3)
    assert meta["positive_bearing_geometries"] == 1 and meta["software_versions"]["scikit-learn"]
    joblib.dump(bundle, tmp_path / "risk.joblib")
    loaded = joblib.load(tmp_path / "risk.joblib")
    np.testing.assert_array_equal(cr.predict_risk(loaded, features.iloc[:3])[0], cr.predict_risk(bundle, features.iloc[:3])[0])


@pytest.mark.parametrize("classes,probabilities,expected", [([0], [1.], 0.), ([1], [1.], 1.), ([1, 0], [.8, .2], .8)])
def test_class_one_probability_not_assumed_column_one(inputs, classes, probabilities, expected):
    class Model:
        classes_ = np.asarray(classes)
        def predict_proba(self, x):
            return np.tile(probabilities, (len(x), 1))
    features = cr.build_features(*inputs)
    bundle = {"model": Model(), "feature_min": features.min().to_numpy(), "feature_max": features.max().to_numpy()}
    np.testing.assert_allclose(cr.predict_risk(bundle, features)[0], expected)


def test_extrapolation_warns_not_automatic_rejection_and_feature_order_checked(inputs):
    features = cr.build_features(*inputs)
    bundle = cr.fit_risk(features, np.zeros(4), np.zeros(4, bool), ["a", "b", "a", "b"], 0, .1)
    features.loc[0, "Alpha"] = -999
    with pytest.warns(RuntimeWarning, match="not calibrated confidence"):
        score, outside = cr.predict_risk(bundle, features)
    assert outside.tolist() == [True, False, False, False]
    policy = {"method": cr.LEARNED, "threshold": 0., "risk_model_status": "constant_single_class"}
    accepted = cr.apply_policy(policy, score, score, score, np.array([False, True, False, False]), {})
    assert accepted.tolist() == [True, False, True, True]
    with pytest.raises(ValueError, match="order"):
        cr.predict_risk(bundle, features.iloc[:, ::-1])


def test_threshold_ties_support_and_combined_closed_bounds():
    score = np.r_[np.zeros(20), 1., 99.]
    hard = np.r_[np.zeros(21, bool), True]
    policy, grid = rc.select_threshold(score, hard, np.r_[np.zeros(20), 1., 0.], np.arange(22), .1, .05, min_support=20)
    # 1/21 fits the cap, so maximum coverage must beat the lower, zero-risk cutoff.
    assert policy["threshold"] == 1 and policy["calibration_accepted_rows"] == 21
    assert len(grid) == 21 and policy["quantile"] == 1.
    tied, _ = rc.select_threshold(np.ones(21), np.zeros(21, bool), np.zeros(21), np.arange(21), .1, .05)
    assert tied["threshold"] == 1 and tied["quantile"] == 0
    tied.update(method=cr.LEARNED, risk_model_status="fitted")
    assert cr.apply_policy(tied, np.ones(22), score, score, hard, {}).sum() == 21
    cdfs = rc.fit_cdfs([1., 2.], [1., 2.], np.zeros(2, bool))
    accepted = cr.apply_policy({"method": rc.METHODS[2], "threshold": 1.}, np.zeros(5),
        [0., 1., 2., 2.01, 1.], [1., 1., 2., 2., 2.01], np.zeros(5, bool), cdfs)
    assert accepted.tolist() == [False, True, True, False, False]


@pytest.mark.parametrize("relative,roc,ap", [([], None, None), ([0., 0.], None, None), ([1., 1.], None, 1.), ([0., 1.], 1., 1.)])
def test_classification_metrics_undefined_and_bins(relative, roc, ap):
    risk = np.array(relative, dtype=float)
    result, bins = cr.score_diagnostics(relative, risk, ["a"] * len(risk), .1)
    assert result["ROC_AUC"] == roc and result["average_precision"] == ap
    assert result["Brier_score"] == (0. if len(risk) else None)
    assert (result["log_loss"] is None) if not len(risk) else np.isfinite(result["log_loss"])
    assert len(bins) == 10 and sum(item["rows"] for item in bins) == len(risk)
    assert bins[9]["rows"] == int((risk == 1).sum())


def test_all72_phase_persistence_label_isolation_and_replay(study, monkeypatch):
    paths, train, folds, manifest, groups, record = study
    partitions, _ = cr.partition_geometries(train, folds, manifest["plan"]["fold_plan"]["folds"], groups)
    original_metrics, original_fit, calls, fits = ra.error_metrics, FakeClassifier.fit, [], []
    def metrics(actual, predicted, retained):
        output = paths["output_dir"]
        assert (output / "frozen_plan.json").is_file() and (output / "partitions.json").is_file()
        if len(calls) < 3:
            assert len(actual) == 96 and not (output / "selected_policies.json").exists()
        elif len(calls) < 6:
            assert len(actual) == 94 and len(fits) == 9 and (output / "risk_models.json").is_file()
        else:
            assert len(fits) == 9 and (output / "selected_policies.json").is_file()
            assert (output / "score_cdfs.npz").is_file() and (output / "audit_scores.npz").is_file()
        calls.append(len(actual))
        return original_metrics(actual, predicted, retained)
    def fit(self, x, y):
        output = paths["output_dir"]
        assert (output / "partitions.csv").is_file() and (output / "frozen_plan.json").is_file()
        assert not (output / "selected_policies.json").exists() and len(x) == 96
        fold = self.parameters["random_state"] - rc.PARTITION_SEED
        expected = train.loc[(partitions.fold_id == fold) & (partitions.partition == "risk_fit")]
        np.testing.assert_array_equal(x[:, 0], expected.Alpha)
        np.testing.assert_array_equal(y, expected.Cd.to_numpy() < .02)
        fits.append((x.copy(), y.copy()))
        return original_fit(self, x, y)
    monkeypatch.setattr(ra, "error_metrics", metrics)
    monkeypatch.setattr(FakeClassifier, "fit", fit)
    tables, report = cr.run_study(**paths)
    assert calls[:6] == [96] * 3 + [94] * 3 and len(fits) == 9
    assert len(tables["audit_summary"]) == report["n_policies"] == 72
    assert len(tables["audit_baseline"]) == 9 and len(tables["full_row_summary"]) == 12
    assert len(tables["risk_classification"]) == 9 and len(tables["risk_probability_bins"]) == 90
    assert len(tables["audit_rows"]) == 574 and len(tables["audit_rows"].filter(like="accept_").columns) == 24
    assert report["risk_models_fitted"] == 9 and report["surrogate_fits"] == report["solver_runs"] == 0
    assert report["qualified_confidence"] is False and report["production_policy_recommendation"] is None
    assert report["holdouts_scored"] is False and report["status"] == "complete_development_only"
    assert set(tables["audit_summary"].row_sha256) == set(tables["audit_baseline"].row_sha256)
    assert set(tables["audit_summary"].empirical_risk_cap) == {.05, .1}
    assert len(pd.read_csv(paths["output_dir"] / "calibration_candidates.csv")) == 72 * 21
    for name, digest in report["artifact_sha256"].items():
        assert ra._digest(paths["output_dir"] / name) == digest
    with np.load(paths["output_dir"] / "audit_scores.npz", allow_pickle=False) as replay:
        for fold in range(3):
            pos = replay[f"fold_{fold}_positions"]
            np.testing.assert_array_equal(pos, np.flatnonzero((partitions.fold_id == fold) & (partitions.partition == "audit")))
            for budget in rc.BUDGETS:
                bundle = joblib.load(paths["output_dir"] / f"risk_model_fold_{fold}_budget_{budget:g}.joblib")
                assert bundle["metadata"]["fit_rows"] == 96
                np.testing.assert_array_equal(replay[f"fold_{fold}_budget_{budget:g}"], (train.iloc[pos].Alpha > 0).astype(float))
    with np.load(paths["output_dir"] / "score_cdfs.npz", allow_pickle=False) as cdfs:
        assert all(len(cdfs[key]) == 94 for key in cdfs.files)
    row = tables["audit_summary"].loc[tables["audit_summary"].method == cr.LEARNED].iloc[0]
    assert row.conditional_risk == 0 and row.FPR == 0 and row.FN == 0
    assert row.partially_retained_geometries == 96 and row.fully_retained_geometries == 0


@pytest.mark.parametrize("change", ["audit_labels", "audit_inputs", "calibration_labels", "fit_labels"])
def test_phase_changes_cannot_leak_upstream(study, change):
    paths, train, folds, manifest, groups, record = study
    _, before = cr.run_study(**paths)
    rows, _ = cr.partition_geometries(train, folds, manifest["plan"]["fold_plan"]["folds"], groups)
    phase = "threshold_calibration" if change == "calibration_labels" else "risk_fit" if change == "fit_labels" else "audit"
    pos = np.flatnonzero(rows.partition == phase)
    if change == "audit_inputs":
        record["raw"][pos] = 99.
        record["prediction"][pos, 0] += 10
    else:
        frame = pd.read_csv(paths["polars"])
        frame.loc[pos, "Cd"] = .02 if change == "fit_labels" else .001
        frame.to_csv(paths["polars"], index=False)
    new = paths["output_dir"].with_name("changed")
    _, after = cr.run_study(**{**paths, "output_dir": new})
    first = json.loads((paths["output_dir"] / "selected_policies.json").read_text())["policies"]
    second = json.loads((new / "selected_policies.json").read_text())["policies"]
    with np.load(paths["output_dir"] / "score_cdfs.npz") as a, np.load(new / "score_cdfs.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    for item in before["risk_models"]:
        changed = ra._digest(new / item["file"])
        assert (changed == item["sha256"]) == (change != "fit_labels")
    if change.startswith("audit"):
        assert first == second
        assert (paths["output_dir"] / "calibration_candidates.csv").read_bytes() == (new / "calibration_candidates.csv").read_bytes()
    elif change == "calibration_labels":
        assert first != second and all(item["threshold"] is None for item in second)
    else:
        assert all(item["status"] == "constant_single_class" for item in after["risk_models"])
        assert [p for p in first if p["method"] != cr.LEARNED] == [p for p in second if p["method"] != cr.LEARNED]


def test_no_eligible_fit_or_calibration_still_reports_all_outcomes(study):
    paths, train, folds, manifest, groups, record = study
    rows, _ = cr.partition_geometries(train, folds, manifest["plan"]["fold_plan"]["folds"], groups)
    record["hard"][rows.partition != "audit"] = True
    record["hard"][np.flatnonzero(rows.partition == "audit")[0]] = True
    tables, report = cr.run_study(**paths)
    assert report["risk_models_fitted"] == 0 and len(report["risk_models"]) == 9
    assert len(tables["audit_summary"]) == 72 and tables["audit_summary"].threshold.isna().all()
    assert tables["audit_summary"].conditional_risk.isna().all()
    assert not tables["audit_rows"].filter(like="accept_").to_numpy().any()
    assert pd.read_csv(paths["output_dir"] / "calibration_candidates.csv").empty
    assert all(item["constant"] == 1 for item in [joblib.load(paths["output_dir"] / model["file"]) for model in report["risk_models"]])


def test_fit_label_changes_are_fold_local_not_pooled(study):
    paths, train, folds, manifest, groups, _ = study
    _, before = cr.run_study(**paths)
    rows, _ = cr.partition_geometries(train, folds, manifest["plan"]["fold_plan"]["folds"], groups)
    pos = np.flatnonzero((rows.fold_id == 0) & (rows.partition == "risk_fit"))
    frame = pd.read_csv(paths["polars"])
    frame.loc[pos, "Cd"] = .02
    frame.to_csv(paths["polars"], index=False)
    new = paths["output_dir"].with_name("fold_zero_changed")
    cr.run_study(**{**paths, "output_dir": new})
    for item in before["risk_models"]:
        assert (ra._digest(new / item["file"]) == item["sha256"]) == (item["fold_id"] != 0)
    first = json.loads((paths["output_dir"] / "selected_policies.json").read_text())["policies"]
    second = json.loads((new / "selected_policies.json").read_text())["policies"]
    assert [p for p in first if p["fold_id"] != 0] == [p for p in second if p["fold_id"] != 0]


@pytest.mark.parametrize("method", cr.METHODS)
def test_every_selected_method_mandatorily_refers_hard_rows(method):
    cdfs = rc.fit_cdfs([.2, .3], [.2, .3], np.zeros(2, bool))
    policy = {"method": method, "threshold": 1., "risk_model_status": "fitted"}
    score, hard = np.array([.2, .3]), np.array([False, True])
    assert cr.apply_policy(policy, score, score, score, hard, cdfs).tolist() == [True, False]


def test_minimum_twenty_geometry_support_and_no_policy_behavior():
    policy, _ = rc.select_threshold(np.zeros(38), np.zeros(38, bool), np.zeros(38), np.repeat(np.arange(19), 2), .1, .1)
    assert policy["threshold"] is None and policy["status"] == "no_eligible_threshold"
    policy.update(method=cr.LEARNED, risk_model_status="fitted")
    assert not cr.apply_policy(policy, np.zeros(2), None, None, np.zeros(2, bool), {}).any()


def test_diagnostics_distinguish_false_accepts_false_referrals_and_partial_geometry():
    actual = np.ones((5, 3))
    predicted = actual.copy()
    predicted[:, 1] += [0., .25, .5, 0., .75]
    result = rc.diagnostics(actual, predicted, list("aabcd"), np.array([True, True, False, False, False]), .125)
    assert {key: result[key] for key in ("TP", "FN", "FP", "TN")} == {"TP": 2, "FN": 1, "FP": 1, "TN": 1}
    assert result["conditional_risk"] == result["FPR"] == .5
    assert result["missed_referral_rate"] == result["unnecessary_fraction_among_referrals"] == pytest.approx(1 / 3)
    assert result["fully_retained_geometries"] == 1 and result["fully_referred_geometries"] == 3
    partial = rc.diagnostics(actual, predicted, list("aabcd"), np.array([True, False, True, False, False]), .125)
    assert partial["partially_retained_geometries"] == 1 and partial["geometry_max_retained_risk"] == 1


@pytest.mark.parametrize("bad", ["timestamp", "source_sha", "variant", "geometry_hash", "coverage_hash", "missing_geometry", "duplicate_geometry"])
def test_frozen_source_geometry_coverage_guards_before_output(study, bad):
    paths, _, _, manifest, _, _ = study
    if bad == "timestamp":
        manifest["run_metadata"]["created_at_utc"] = "different"
    elif bad == "source_sha":
        manifest["run_metadata"]["source_sha256"] = "different"
    elif bad == "variant":
        manifest["study_variant"] = "different"
    elif bad == "geometry_hash":
        manifest["run_metadata"]["dataset"]["geometry_sha256"] = "different"
    elif bad == "coverage_hash":
        paths["geometry_coverage"].write_text("different")
    else:
        geometry = pd.read_csv(paths["geometry"])
        geometry = geometry.iloc[1:] if bad == "missing_geometry" else pd.concat([geometry, geometry.iloc[:1]])
        geometry.to_csv(paths["geometry"], index=False)
        manifest["run_metadata"]["dataset"]["geometry_sha256"] = ra._digest(paths["geometry"])
    (paths["selective_run"] / "fold_study.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        cr.run_study(**paths)
    assert not paths["output_dir"].exists()


def test_source_loader_validation_failure_propagates_before_output(study, monkeypatch):
    paths = study[0]
    def reject(*args):
        raise ValueError("18-fit/three-seed/source/row alignment contract rejected")
    monkeypatch.setattr(ra, "load_run", reject)
    with pytest.raises(ValueError, match="18-fit"):
        cr.run_study(**paths)
    assert not paths["output_dir"].exists()


@pytest.mark.parametrize("bad", ["overlap", "missing_train", "duplicate_row"])
def test_canonical_holdout_and_row_identity_guards(study, bad):
    paths = study[0]
    if bad == "overlap":
        split = json.loads(paths["split"].read_text())
        split["split_geometries"]["test"].append("g000")
        paths["split"].write_text(json.dumps(split))
    else:
        frame = pd.read_csv(paths["polars"])
        if bad == "missing_train":
            frame = frame.iloc[2:]
        else:
            frame.iloc[1] = frame.iloc[0]
        frame.to_csv(paths["polars"], index=False)
    with pytest.raises(ValueError):
        cr.run_study(**paths)
    assert not paths["output_dir"].exists()


@pytest.mark.parametrize("symlink", [False, True])
def test_fresh_output_guard_precedes_any_source_read(tmp_path, symlink):
    output = tmp_path / "existing"
    if symlink:
        output.symlink_to(tmp_path / "nonexistent")
    else:
        output.mkdir()
    with pytest.raises(ValueError, match="fresh"):
        cr.run_study(tmp_path / "absent", None, None, None, None, output)


@pytest.mark.cloud_fit
@pytest.mark.skipif(os.environ.get("KAGGLE_CPU_TESTS") != "1" or not Path("/kaggle/working").is_dir(),
                    reason="Real HistGB fitting is restricted to the explicitly enabled Kaggle CPU test")
def test_cloud_histgb_fit_and_portable_roundtrip(tmp_path, monkeypatch):
    from sklearn.ensemble import HistGradientBoostingClassifier

    monkeypatch.setattr(cr, "HistGradientBoostingClassifier", HistGradientBoostingClassifier)
    features = pd.DataFrame(np.zeros((800, len(cr.FEATURE_NAMES))), columns=cr.FEATURE_NAMES)
    features["Alpha"] = np.r_[np.full(400, -1.), np.full(400, 1.)]
    relative = np.r_[np.zeros(400), np.ones(400)]
    bundle = cr.fit_risk(features, relative, np.zeros(800, bool), np.repeat(np.arange(40), 20), 0, .1)
    assert bundle["metadata"]["classifier_fitted"] and bundle["model"].n_iter_ == 100
    assert bundle["model"].get_params()["early_stopping"] is False
    before, _ = cr.predict_risk(bundle, features)
    assert before[:400].mean() < before[400:].mean()
    path = tmp_path / "risk.joblib"
    joblib.dump(bundle, path)
    loaded = joblib.load(path)
    np.testing.assert_array_equal(before, cr.predict_risk(loaded, features)[0])
