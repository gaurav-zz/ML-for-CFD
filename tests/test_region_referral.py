"""Cloud-only execution by the coordinator; synthetic saved arrays, no estimators."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.training import region_referral as rr


def points(ids=("001", "001", "1", "1")):
    n = len(ids)
    return pd.DataFrame({"geometry_id": ids, "Alpha": np.tile([-5., 0.], n // 2), "Re": 1e5, "Ncrit": 9.,
        "hard_referral": False, **{f"risk_budget_{b:g}": np.tile([.1, .8], n // 2) for b in rr.rc.BUDGETS},
        "actual_Cl": 1., "predicted_Cl": 1., "actual_Cd": 1., "predicted_Cd": 1.,
        "actual_Cm": 0., "predicted_Cm": 0., "partition": rr.PHASE, "fold_id": 0})


def groups(n=20, *, score=.2, relative=0.):
    return pd.DataFrame({"geometry_id": [f"{i:03d}" for i in range(n)], "score": score,
                         "hard_referral": False, "max_relative_error": relative})


def test_group_max_and_application_are_truth_independent():
    frame = points()
    before = frame.copy(deep=True)
    scores = rr.region_scores(frame, .2)
    assert scores.score.tolist() == [.8, .8] and scores.n_rows.tolist() == [2, 2]
    policy = {"Cd_relative_error_budget": .2, "threshold": .8}
    accepted = rr.apply_policy(frame, policy)
    pd.testing.assert_frame_equal(frame, before)
    frame["actual_Cd"], frame["predicted_Cd"] = np.nan, -1.
    pd.testing.assert_frame_equal(scores, rr.region_scores(frame, .2))
    np.testing.assert_array_equal(accepted, rr.apply_policy(frame, policy))
    assert accepted.all()


def test_any_hard_point_forces_whole_group_referral_without_subdivision():
    frame = points()
    frame.loc[0, "hard_referral"] = True
    result = rr.apply_policy(frame, {"Cd_relative_error_budget": .2, "threshold": 1.})
    assert result.tolist() == [False, False, True, True]
    assert rr.region_scores(frame, .2).hard_referral.tolist() == [True, False]


def test_exact_re_ncrit_band_boundaries_and_string_ids():
    frame = points(("001",) * 8 + ("1",) * 2)
    frame["Alpha"] = [-10., -9., 0., 1., 10., 11., 2., 3., -5., 0.]
    frame.loc[6, "Re"] = np.nextafter(1e5, np.inf)
    frame.loc[7, "Ncrit"] = np.nextafter(9., np.inf)
    result = rr.region_scores(frame, .2)
    assert len(result) == 7 and set(result.geometry_id) == {"001", "1"}
    standard = result.loc[result.geometry_id.eq("001") & result.Re.eq(1e5) & result.Ncrit.eq(9.)]
    assert standard.alpha_band.tolist() == sorted(rr.region.BANDS)
    assert standard.set_index("alpha_band").n_rows.to_dict() == dict(zip(rr.region.BANDS, [1, 2, 2, 1]))


def test_lower_quantiles_are_equal_region_weight_not_row_weight():
    frame = points(("large",) * 100 + tuple(f"small{i}" for i in range(9) for _ in range(2)))
    frame.loc[:99, "Alpha"] = np.linspace(-9., 0., 100)
    frame.loc[:99, "risk_budget_0.2"] = .1
    frame.loc[100:, "risk_budget_0.2"] = .9
    aggregated = rr.region_scores(frame, .2).assign(max_relative_error=0.)
    policy, grid = rr.select_threshold(aggregated, .2, .05, min_support=1)
    assert len(grid) == 21 and grid[0]["threshold"] == .1 and grid[10]["threshold"] == .9
    assert policy["threshold"] == .9 and policy["calibration_accepted_regions"] == 10
    assert np.quantile(frame["risk_budget_0.2"], .5, method="lower") == .1
    assert np.quantile(aggregated.score, .5, method="lower") == .9
    _, row_grid = rr.rc.select_threshold(frame["risk_budget_0.2"].to_numpy(), np.zeros(len(frame), bool),
        np.zeros(len(frame)), frame.geometry_id.to_numpy(), .2, .05, min_support=1)
    assert row_grid[10]["accepted_rows"] == 100 and grid[10]["accepted_regions"] == 10


def test_minimum_support_20_and_no_policy_empty_denominators():
    policy, grid = rr.select_threshold(groups(19), .2, .05)
    assert policy["threshold"] is None and policy["calibration_conditional_risk"] is None
    assert len(grid) == 21 and not any(x["selected"] for x in grid)
    assert rr.select_threshold(groups(20), .2, .05)[0]["threshold"] == .2
    hard = groups(20).assign(hard_referral=True)
    policy, grid = rr.select_threshold(hard, .2, .1)
    assert policy["threshold"] is None and len(grid) == 21
    assert all(x["threshold"] is None and x["conditional_risk"] is None for x in grid)
    assert not rr.apply_policy(points(), policy).any()
    unavailable, _ = rr.select_threshold(groups(), .2, .1, unavailable=True)
    assert unavailable["threshold"] is None
    assert rr.select_threshold(groups(40).assign(geometry_id="one"), .2, .1)[0]["threshold"] is None
    empty, grid = rr.select_threshold(groups(0), .2, .1)
    assert empty["threshold"] is None and empty["calibration_actual_coverage"] is None and len(grid) == 21


def test_ties_are_not_split_and_all_candidates_are_evaluated():
    tied = groups(40)
    policy, grid = rr.select_threshold(tied, .2, .05)
    assert policy["quantile"] == 0 and policy["threshold"] == .2
    assert all(x["accepted_regions"] == 40 for x in grid)
    assert sum(x["selected"] for x in grid) == 1
    nonmonotone = groups(40)
    nonmonotone["score"] = np.arange(40) / 40
    nonmonotone.loc[0, "max_relative_error"] = 1.
    policy, grid = rr.select_threshold(nonmonotone, .2, .05)
    assert not grid[0]["eligible"] and grid[-1]["eligible"] and policy["calibration_accepted_regions"] == 40


def test_equal_coverage_tie_prefers_lower_threshold(monkeypatch):
    # Exercise the shared selector's tie rule, independent of quantile ordering.
    monkeypatch.setattr(rr.rc, "candidate_thresholds", lambda score, hard: [
        {"quantile": .5, "threshold": .8}, {"quantile": 0., "threshold": .2}])
    policy, grid = rr.select_threshold(groups(), .2, .05)
    assert policy["threshold"] == .2 and grid[1]["selected"]


def test_hidden_error_group_cap_differs_from_point_row_cap():
    relative = np.zeros(200)
    relative[0] = 1.
    row = rr.ra.sensitivity(relative, np.ones(200, bool), .2)
    table = pd.DataFrame({"max_relative_error": [1., 0.], "retention": ["fully_retained"] * 2})
    group = rr.group_confusion(table, .2)
    assert row["false_accept_fraction_among_retained"] == .005
    assert group["group_conditional_risk"] == .5
    assert group["group_FN"] == group["group_TN"] == 1
    policy, _ = rr.select_threshold(groups(2).assign(max_relative_error=[1., 0.]), .2, .05, min_support=1)
    assert policy["threshold"] is None
    table["retention"] = ["partially_retained", "fully_referred"]
    matrix = rr.group_confusion(table, .2)
    assert matrix["group_TP"] == matrix["group_FP"] == 1 and matrix["group_conditional_risk"] is None


@pytest.mark.parametrize("column,value", [("risk_budget_0.2", -1.), ("risk_budget_0.2", 1.01),
    ("risk_budget_0.2", np.nan), ("Alpha", np.inf), ("Re", 0.), ("Ncrit", np.nan),
    ("geometry_id", 1), ("geometry_id", " "), ("hard_referral", "FALSE")])
def test_invalid_input_scores_and_identities(column, value):
    frame = points()
    if column in ("geometry_id", "hard_referral"):
        frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        rr.region_scores(frame, .2)


@pytest.mark.parametrize("budget,cap,support", [(.3, .05, 20), (.2, .2, 20), (.2, .05, 0), (.2, .05, True)])
def test_frozen_budget_cap_support_contract(budget, cap, support):
    with pytest.raises(ValueError):
        rr.select_threshold(groups(), budget, cap, min_support=support)


@pytest.fixture
def frozen_source(tmp_path, monkeypatch):
    """Real file hashes/NPZ/CSV, mocked primary loader only; no sibling test imports."""
    frames = []
    for fold in range(3):
        for phase, count in (("risk_fit", 1), (rr.PHASE, 21), ("audit", 2)):
            frame = points(tuple(f"{fold}:{phase}:{g:03d}" for g in range(count) for _ in range(2)))
            frame["fold_id"], frame["partition"] = fold, phase
            if phase == "audit":
                for budget in rr.rc.BUDGETS:
                    frame[f"risk_budget_{budget:g}"] = [.1, .9, .1, .1]
                frame.loc[3, "predicted_Cd"] = 1.3
            frames.append(frame)
    inputs = pd.concat(frames, ignore_index=True)
    inputs.insert(0, "canonical_train_position", np.arange(len(inputs)))
    inputs["raw_log_Cd_std"] = .01
    train = inputs[rr.ra.KEYS].copy()
    for target in rr.ra.TARGETS:
        train[target] = inputs[f"actual_{target}"]
    record = {"prediction": inputs[[f"predicted_{t}" for t in rr.ra.TARGETS]].to_numpy(),
              "raw": np.full(len(inputs), .01), "hard": np.zeros(len(inputs), bool),
              "array_fingerprints": {"frozen": "fixture"}, "trial_configs": {"fixture": "Cdp.1/42,43,44"}}
    parts = inputs[rr.region.IDENTITY]
    identities = {str(f): {phase: {"n_rows": len(g), "n_geometries": g.geometry_id.nunique(),
        "geometry_ids": g.geometry_id.unique().tolist(), "row_sha256": rr.ra._row_hash(g)}
        for phase, g in frame.groupby("partition")} for f, frame in inputs.groupby("fold_id")}
    source, selective = tmp_path / "conditional", tmp_path / "selective"
    source.mkdir()
    selective.mkdir()
    polars, split = tmp_path / "polars.csv", tmp_path / "split.json"
    train.to_csv(polars, index=False)
    rr.rc._json(split, {"split_geometries": {}})
    manifest = {"study_variant": rr.rc.SOURCE_VARIANT, "run_metadata": {"created_at_utc": rr.rc.SOURCE_CREATED_AT},
                "plan": {"fold_plan": {"folds": {}}}}
    rr.rc._json(selective / "fold_study.json", manifest)
    provenance = {"source_sha256": rr.cr.SOURCE_SHA256, "manifest_sha256": rr.ra._digest(selective / "fold_study.json"),
                  "partition_row_hashes": {"fixture": "partition"}}
    monkeypatch.setattr(rr.ra, "load_train", lambda *args: train.copy())
    def load_run(path, actual, digest, mode):
        assert mode == "selective_scaling" and digest == rr.ra._digest(polars)
        pd.testing.assert_frame_equal(actual, train)
        return {rr.rc.CONFIGURATION: record}, inputs.fold_id.to_numpy(), provenance
    monkeypatch.setattr(rr.ra, "load_run", load_run)
    monkeypatch.setattr(rr.cr, "partition_geometries", lambda *args: (parts.copy(), identities))
    monkeypatch.setattr(rr.region, "FULL_ROWS", len(train))
    monkeypatch.setattr(rr.region, "FULL_GEOMETRIES", train.geometry_id.nunique())
    monkeypatch.setattr(rr.region, "AUDIT_ROWS", (4, 4, 4))
    monkeypatch.setattr(rr.region, "AUDIT_GEOMETRIES", (2, 2, 2))
    policies = [dict(fold_id=f, method=m, Cd_relative_error_budget=b, empirical_risk_cap=c, threshold=.5,
                    status="selected", risk_model_status="fitted" if m == rr.cr.LEARNED else None)
                for f in range(3) for m in rr.cr.METHODS for b in rr.rc.BUDGETS for c in rr.rc.RISK_CAPS]
    audit = inputs.loc[inputs.partition.eq("audit")].copy()
    for method in rr.rc.METHODS:
        audit[method] = .01
    audit["combined_outside_calibration_support"] = False
    for budget in rr.rc.BUDGETS:
        audit[f"risk_extrapolation_budget_{budget:g}"] = False
    for p in policies:
        audit[rr.region.acceptance_column(p)] = audit[f"risk_budget_{p['Cd_relative_error_budget']:g}"].le(.5)
    audit.to_csv(source / "audit_rows.csv", index=False)
    parts.to_csv(source / "partitions.csv", index=False)
    rr.rc._json(source / "partitions.json", identities)
    selection, audit_scores, cdfs, models = {}, {}, {}, []
    for fold in range(3):
        for phase in ("risk_fit", rr.PHASE, "audit"):
            frame = inputs.loc[inputs.fold_id.eq(fold) & inputs.partition.eq(phase)]
            target, prefix = (audit_scores, f"fold_{fold}") if phase == "audit" else (selection, f"fold_{fold}_{phase}")
            target[f"{prefix}_positions"] = frame.canonical_train_position.to_numpy()
            for budget in rr.rc.BUDGETS:
                target[f"{prefix}_budget_{budget:g}"] = frame[f"risk_budget_{budget:g}"].to_numpy()
                target[f"{prefix}_outside_budget_{budget:g}"] = np.zeros(len(frame), bool)
            if phase == rr.PHASE:
                cdfs[f"fold_{fold}_raw"] = np.full(len(frame), .01)
                cdfs[f"fold_{fold}_geometry"] = np.full(len(frame), .01)
        for budget in rr.rc.BUDGETS:
            filename = f"risk_model_fold_{fold}_budget_{budget:g}.joblib"
            (source / filename).write_bytes(b"Never deserialize this fixture")
            models.append(dict(fold_id=fold, Cd_relative_error_budget=budget, file=filename,
                sha256=rr.ra._digest(source / filename), feature_names=list(rr.cr.FEATURE_NAMES), status="fitted"))
    for name, values in (("selection_scores", selection), ("audit_scores", audit_scores), ("score_cdfs", cdfs)):
        np.savez_compressed(source / f"{name}.npz", **values)
    rr.rc._json(source / "risk_models.json", {"models": models})
    plan = {"status": "development_only", "source": {**provenance, "array_fingerprints": record["array_fingerprints"],
        "trial_config_sha256": hashlib.sha256(json.dumps(record["trial_configs"], sort_keys=True).encode()).hexdigest()},
        "feature_names": list(rr.cr.FEATURE_NAMES), "inputs": {k: {"sha256": rr.ra._digest(p)} for k, p in (("polars", polars), ("split", split))},
        "implementation_sha256": {}, "partition_sha256": {name: rr.ra._digest(source / name) for name in ("partitions.csv", "partitions.json")}}
    rr.rc._json(source / "frozen_plan.json", plan)
    rr.rc._json(source / "selected_policies.json", {"status": "development_only", "policies": policies,
        "frozen_artifact_sha256": {name: rr.ra._digest(source / name) for name in
            ("frozen_plan.json", "selection_scores.npz", "score_cdfs.npz", "risk_models.json")}})
    summaries = [{**p, "row_sha256": identities[str(p["fold_id"])]["audit"]["row_sha256"]} for p in policies]
    for name in ("audit_summary", "audit_baseline", "full_row_summary"):
        pd.DataFrame(summaries).to_csv(source / f"{name}.csv", index=False)
    report = {**plan, "status": "complete_development_only", "surrogate_fits": 0, "solver_runs": 0,
        "qualified_confidence": False, "production_policy_recommendation": None, "holdouts_scored": False,
        "n_rows": len(inputs), "n_geometries": train.geometry_id.nunique(), "n_policies": 72, "audit_summary": summaries,
        "artifact_sha256": {p.name: rr.ra._digest(p) for p in source.iterdir()}}
    rr.rc._json(source / "summary.json", report)
    rr.rc._json(tmp_path / "cloud-validation.json", {"status": "execution_completed", "source_sha256": rr.CONDITIONAL_SHA256,
                                                     "surrogate_fits": 0, "solver_runs": 0})
    return source, selective, polars, split, inputs, train, record, policies


def test_all18_frozen_before_any_audit_metrics_and_artifact_hash_contract(frozen_source, tmp_path, monkeypatch):
    source, selective, polars, split, inputs, _, _, controls = frozen_source
    output = tmp_path / "result"
    original = rr.region.load_run
    original_errors = rr.ra.error_metrics
    def guarded_errors(actual, predicted, retained):
        if len(actual) == 42:
            assert not (output / "selected_policies.json").exists()
        else:
            assert len(json.loads((output / "selected_policies.json").read_text())["policies"]) == 18
        return original_errors(actual, predicted, retained)
    monkeypatch.setattr(rr.ra, "error_metrics", guarded_errors)
    def guarded(*args, **kwargs):
        frozen = json.loads((output / "selected_policies.json").read_text())
        assert len(frozen["policies"]) == 18
        for name, digest in frozen["frozen_artifact_sha256"].items():
            assert rr.ra._digest(output / name) == digest
        assert not (output / "audit_summary.csv").exists()
        return original(*args, **kwargs)
    monkeypatch.setattr(rr.region, "load_run", guarded)
    tables, report = rr.run_study(source, selective, polars, split, output)
    assert len(tables["audit_summary"]) == len(tables["point_control_summary"]) == report["n_policies"] == 18
    assert len(tables["calibration_candidates"]) == 378 and len(tables["audit_baseline"]) == 9
    assert report["n_audit_rows"] == 12 and report["n_audit_geometries"] == 6
    assert report["source_full_oof_rows"] == len(inputs) and report["source_full_oof_geometries"] == 72
    assert report["status"] == "complete_development_only" and report["qualified_confidence"] is False
    assert report["production_policy_recommendation"] is None
    assert report["surrogate_fits"] == report["risk_fits"] == report["solver_runs"] == 0
    for name, digest in report["artifact_sha256"].items():
        assert rr.ra._digest(output / name) == digest
    for name in ("partitions.csv", "partitions.json"):
        assert (output / name).read_bytes() == (source / name).read_bytes()
    assert set(tables["region_metrics"].arm) == {"complete_region", "point_control"}
    candidate = tables["region_metrics"].query("arm == 'complete_region'")
    assert not candidate.retention.eq("partially_retained").any()
    assert tables["region_metrics"].query("arm == 'point_control'").retention.eq("partially_retained").any()
    saved = pd.read_csv(source / "audit_rows.csv", dtype={"geometry_id": str}).sort_values("canonical_train_position")
    result = tables["audit_rows"].sort_values("canonical_train_position")
    for p in controls:
        np.testing.assert_array_equal(result[rr.region.acceptance_column(p)], saved[rr.region.acceptance_column(p)])
    assert tables["audit_baseline"].actual_coverage.eq(1).all()


def test_calibration_labels_select_only_with_strict_budget_boundary(frozen_source):
    frame = frozen_source[4].loc[lambda x: x.partition.eq(rr.PHASE)].copy()
    controls = [p for p in frozen_source[-1] if p["method"] == rr.cr.LEARNED]
    frame["actual_Cd"], frame["predicted_Cd"] = 5., 6.
    policies, _ = rr.calibrate_rows(frame, controls)
    assert all(p["threshold"] == .8 for p in policies if p["Cd_relative_error_budget"] == .2)
    assert all(p["threshold"] is None for p in policies if p["Cd_relative_error_budget"] < .2)
    scores = rr.region_scores(frame.loc[frame.fold_id.eq(0)], .2)
    frame["predicted_Cd"] = 7.
    changed, _ = rr.calibrate_rows(frame, controls)
    assert all(p["threshold"] is None for p in changed)
    pd.testing.assert_frame_equal(scores, rr.region_scores(frame.loc[frame.fold_id.eq(0)], .2))


def test_audit_label_changes_cannot_change_thresholds_or_point_control(frozen_source):
    source, selective, polars, split, _, _, _, _ = frozen_source
    inputs, _, _, controls, _ = rr.load_inputs(source, selective, polars, split)
    calibration = inputs.loc[inputs.partition.eq(rr.PHASE)]
    policies, grid = rr.calibrate_rows(calibration, controls)
    rows, _, _ = rr.region.load_run(source, require_source_sha256=rr.CONDITIONAL_SHA256)
    before = rr.evaluate_audit(rows, policies, controls)
    rows["actual_Cd"] = .01
    after = rr.evaluate_audit(rows, policies, controls)
    repeated, repeated_grid = rr.calibrate_rows(calibration, controls)
    assert repeated == policies
    pd.testing.assert_frame_equal(grid, repeated_grid)
    np.testing.assert_array_equal(before["audit_summary"].retained_rows, after["audit_summary"].retained_rows)
    np.testing.assert_array_equal(before["point_control_summary"].retained_rows, after["point_control_summary"].retained_rows)
    assert after["audit_summary"].conditional_risk.eq(1.).all()
    assert not before["audit_summary"].conditional_risk.eq(1.).all()


@pytest.mark.parametrize("phase", ["risk_fit", "audit", "calibration"])
def test_only_original_threshold_calibration_labels_allowed(frozen_source, phase):
    frame = frozen_source[4].copy()
    controls = [p for p in frozen_source[-1] if p["method"] == rr.cr.LEARNED]
    frame["partition"] = phase
    with pytest.raises(ValueError, match="threshold-calibration"):
        rr.calibrate_rows(frame, controls)


@pytest.mark.parametrize("column,value", [("actual_Cd", 0.), ("predicted_Cd", 0.), ("predicted_Cd", -1.),
                                         ("actual_Cl", np.inf), ("predicted_Cm", np.nan)])
def test_calibration_requires_finite_true_and_predicted_coefficients(frozen_source, column, value):
    frame = frozen_source[4].loc[lambda x: x.partition.eq(rr.PHASE)].copy()
    frame.loc[frame.index[0], column] = value
    with pytest.raises(ValueError):
        rr.calibrate_rows(frame, [p for p in frozen_source[-1] if p["method"] == rr.cr.LEARNED])


@pytest.mark.parametrize("column,value", [("actual_Cd", .5), ("predicted_Cd", .5), ("risk_budget_0.2", .3),
                                         ("hard_referral", True), ("raw_log_Cd_std", .3), ("Alpha", -4.)])
def test_aligned_audit_rejects_different_source_truth_prediction_score_hard_identity(frozen_source, column, value):
    source, selective, polars, split, _, train, record, _ = frozen_source
    inputs = rr.load_inputs(source, selective, polars, split)[0]
    rows = rr.region.load_run(source)[0]
    rr.validate_audit_alignment(rows.iloc[::-1], inputs, train, record)
    rows.loc[rows.index[0], column] = value
    with pytest.raises(ValueError):
        rr.validate_audit_alignment(rows, inputs, train, record)


@pytest.mark.parametrize("change", ["digest", "source_hash", "cloud_hash", "polars", "split", "partition"])
def test_bad_source_rejected_before_output(frozen_source, tmp_path, change):
    source, selective, polars, split, *_ = frozen_source
    if change == "digest":
        with (source / "selection_scores.npz").open("ab") as stream:
            stream.write(b"changed")
    elif change in ("polars", "split"):
        with (polars if change == "polars" else split).open("a") as stream:
            stream.write("\n")
    elif change == "cloud_hash":
        path = source.parent / "cloud-validation.json"
        report = json.loads(path.read_text())
        report["source_sha256"] = "0" * 64
        path.write_text(json.dumps(report))
    else:
        path = source / "summary.json"
        report = json.loads(path.read_text())
        if change == "source_hash":
            report["source"]["source_sha256"] = "0" * 64
        else:
            report["artifact_sha256"]["partitions.csv"] = "0" * 64
        path.write_text(json.dumps(report))
    output = tmp_path / "absent"
    with pytest.raises(ValueError):
        rr.run_study(source, selective, polars, split, output)
    assert not output.exists()


@pytest.mark.parametrize("change", ["calibration_position", "risk_fit_position", "audit_position", "score", "unused_fit_score"])
def test_saved_npz_alignment_and_risk_fit_scores_are_not_reused(frozen_source, tmp_path, change):
    source, selective, polars, split, *_ = frozen_source
    filename = "audit_scores.npz" if change == "audit_position" else "selection_scores.npz"
    path = source / filename
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if change == "audit_position":
        arrays["fold_0_positions"][0] = arrays["fold_0_positions"][1]
    elif change in ("calibration_position", "risk_fit_position"):
        phase = rr.PHASE if change == "calibration_position" else "risk_fit"
        arrays[f"fold_0_{phase}_positions"][0] = arrays[f"fold_0_{phase}_positions"][1]
    else:
        phase = "risk_fit" if change == "unused_fit_score" else rr.PHASE
        arrays[f"fold_0_{phase}_budget_0.2"][:] = np.nan if change == "unused_fit_score" else 1.1
    np.savez_compressed(path, **arrays)
    path = source / "selected_policies.json"
    selected = json.loads(path.read_text())
    if filename in selected["frozen_artifact_sha256"]:
        selected["frozen_artifact_sha256"][filename] = rr.ra._digest(source / filename)
    path.write_text(json.dumps(selected))
    path = source / "summary.json"
    report = json.loads(path.read_text())
    for name in (filename, "selected_policies.json"):
        report["artifact_sha256"][name] = rr.ra._digest(source / name)
    path.write_text(json.dumps(report))
    if change == "unused_fit_score":
        inputs, _, _, controls, _ = rr.load_inputs(source, selective, polars, split)
        assert set(inputs.partition) == {rr.PHASE, "audit"}
        policies, _ = rr.calibrate_rows(inputs.loc[inputs.partition.eq(rr.PHASE)], controls)
        assert len(policies) == 18 and all(p["threshold"] == .8 for p in policies)
    else:
        output = tmp_path / "absent"
        with pytest.raises(ValueError):
            rr.run_study(source, selective, polars, split, output)
        assert not output.exists()


def test_all_referral_tables_keep_undefined_risk_and_full_baseline(frozen_source):
    source, _, _, _, _, _, _, controls = frozen_source
    controls = [p for p in controls if p["method"] == rr.cr.LEARNED]
    rows = rr.region.load_run(source)[0]
    policies = [{**p, "method": rr.METHOD, "status": "no_eligible_threshold", "threshold": None} for p in controls]
    tables = rr.evaluate_audit(rows, policies, controls)
    assert len(tables["audit_summary"]) == 18 and len(tables["audit_baseline"]) == 9
    for column in ("conditional_risk", "group_conditional_risk", "group_cap_met", "Cd_rmse"):
        assert tables["audit_summary"][column].isna().all()
    assert tables["audit_summary"].retained_rows.eq(0).all()
    assert tables["audit_baseline"].retained_rows.eq(4).all()


@pytest.mark.parametrize("symlink", [False, True])
def test_fresh_guard_precedes_any_source_access(tmp_path, symlink):
    output = tmp_path / "exists"
    output.symlink_to(tmp_path / "missing") if symlink else output.mkdir()
    with pytest.raises(ValueError, match="fresh"):
        rr.run_study("missing", "missing", "missing", "missing", output)
