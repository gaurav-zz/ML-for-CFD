"""Synthetic/cloud-run tests only; no estimators, solver calls or real dataset fixtures."""

import json

import numpy as np
import pandas as pd
import pytest

from src.training import region_analysis as region


@pytest.fixture
def sample():
    policy = dict(fold_id=7, method=region.METHODS[0], Cd_relative_error_budget=.1,
                  empirical_risk_cap=.05, status="selected", threshold=.5)
    rows = pd.DataFrame({"canonical_train_position": np.arange(8), "geometry_id": ["001"] * 4 + ["1"] * 2 + ["referred"] * 2,
        "Alpha": [-10., -5., 0., 5., -5., 0., -5., 0.], "Re": 1e5, "Ncrit": 9., "fold_id": 7,
        "partition": "audit", "actual_Cl": 1., "predicted_Cl": 1., "actual_Cd": 1.,
        "predicted_Cd": [1., 1.25, 2., 1., 1., 1.25, 1., 1.5], "actual_Cm": 0., "predicted_Cm": 0.,
        "hard_referral": False, "combined_outside_calibration_support": False,
        **{method: .5 for method in region.rc.METHODS},
        **{f"risk_budget_{b:g}": .5 for b in region.rc.BUDGETS},
        **{f"risk_extrapolation_budget_{b:g}": False for b in region.rc.BUDGETS},
        region.acceptance_column(policy): [True, True, False, True, True, True, False, False]})
    return rows, [policy]


def test_fixed_closed_band_boundaries_and_finite_requirement():
    assert region.alpha_bands(np.array([-180., -10., -9.99, 0., .01, 10., 10.01, 180.])).tolist() == [
        region.BANDS[0], region.BANDS[0], region.BANDS[1], region.BANDS[1],
        region.BANDS[2], region.BANDS[2], region.BANDS[3], region.BANDS[3]]
    for bad in ([np.nan], [np.inf], ["10"]):
        with pytest.raises(ValueError):
            region.alpha_bands(bad)


@pytest.mark.parametrize("values", [[True, False], ["True", "False"]])
def test_frozen_boolean_parsing(values):
    assert region.frozen_boolean(values).tolist() == [True, False]


@pytest.mark.parametrize("values", [["false"], ["TRUE"], [" False"], ["0"], [0, 1], [None], [np.nan], [True, "False"]])
def test_invalid_frozen_boolean_rejected(values):
    with pytest.raises(ValueError, match="boolean"):
        region.frozen_boolean(values)


def test_baselines_preserve_all_rows_groups_and_hard_referrals(sample):
    rows, policies = sample
    rows.loc[7, "hard_referral"] = True
    before = rows.copy(deep=True)
    tables = region.analyze_rows(rows, policies)
    pd.testing.assert_frame_equal(rows, before)
    assert tables["point_summary"].iloc[0].n_rows == 8
    assert tables["point_baseline"].n_rows.tolist() == [8, 8, 8]
    assert tables["point_baseline"].actual_coverage.eq(1).all()
    for name in region.GROUPS:
        baseline = tables[f"{name}_baseline"]
        assert baseline.groupby("Cd_relative_error_budget").n_rows.sum().tolist() == [8] * 3
        assert baseline.row_coverage.eq(1).all() and baseline.retention.eq("fully_retained").all()
    assert set(tables["geometry_metrics"].geometry_id) == {"001", "1", "referred"}
    assert tables["region_metrics"].n_rows.sum() == 8
    assert tables["condition_summary"].n_rows.sum() == 8


def test_partial_geometry_and_region_whole_sample_max_exposes_hidden_risk(sample):
    tables = region.analyze_rows(*sample)
    geometry = tables["geometry_metrics"].set_index("geometry_id").loc["001"]
    assert geometry.retention == "partially_retained" and geometry.row_coverage == .75
    assert geometry.max_relative_error == 1 and geometry.retained_max_relative_error == .25
    partial = tables["region_metrics"].query("retention == 'partially_retained'").iloc[0]
    assert partial.geometry_id == "001" and partial.alpha_band == region.BANDS[1]
    assert partial.n_rows == 2 and partial.row_coverage == .5
    assert partial.max_relative_error == 1 and partial.retained_max_relative_error == .25
    summary = tables["region_summary"].iloc[0]
    assert summary.region_fully_retained_groups == 3
    assert summary.region_partially_retained_groups == summary.region_fully_referred_groups == 1
    assert summary.region_fully_retained_groups_with_over_budget_points == 1
    assert summary.region_partially_retained_groups_with_over_budget_points == 1
    assert summary.geometry_accepted_group_max_relative_error_max == 1
    assert summary.geometry_accepted_group_retained_max_relative_error_max == .25
    assert summary.region_min_row_coverage == 0
    assert summary.region_accepted_group_row_coverage_min == .5
    failures = tables["failures_diagnostic"]
    assert (failures.retention == "fully_referred").any()
    assert set(failures.grouping) == {"region", "polar", "geometry"}


def test_zero_retained_point_risk_does_not_qualify_whole_sample(sample):
    rows, policies = sample
    rows.loc[[1, 5], "predicted_Cd"] = 1.
    tables = region.analyze_rows(rows, policies)
    assert tables["point_summary"].iloc[0].conditional_risk == 0
    partial = tables["geometry_metrics"].set_index("geometry_id").loc["001"]
    assert partial.retained_over_budget_fraction == partial.retained_max_relative_error == 0
    assert partial.over_budget_fraction == .25 and partial.max_relative_error == 1
    assert partial.retention == "partially_retained"


def test_strict_budget_boundary_and_group_confusion_totals(sample):
    rows, policies = sample
    old = region.acceptance_column(policies[0])
    policies[0]["Cd_relative_error_budget"] = .2
    rows = rows.rename(columns={old: region.acceptance_column(policies[0])})
    rows["actual_Cd"], rows["predicted_Cd"] = 5., 6.
    rows.loc[2, "predicted_Cd"] = 6.01
    tables = region.analyze_rows(rows, policies)
    point = tables["point_summary"].iloc[0]
    assert point.TP == 1 and point.FN == 0 and point.TN == 5 and point.FP == 2
    for name in ("region_metrics", "polar_metrics", "geometry_metrics", "condition_summary"):
        for count in ("TP", "FP", "FN", "TN"):
            assert tables[name][count].sum() == point[count]


def test_polar_reference_counts_are_counts_not_performance(sample):
    result = region.analyze_rows(*sample)["region_summary"].iloc[0]
    assert result.baseline_reference_points == 8 and result.referred_reference_points == 3
    assert result.baseline_polar_reference_requests == 3
    assert result.polar_reference_requests_with_any_referral == 2
    assert not any("speedup" in c or "seconds" in c for c in result.index)


def test_truth_changes_do_not_change_frozen_acceptance_or_tied_score_groups(sample):
    rows, policies = sample
    before = region.analyze_rows(rows, policies)
    rows["actual_Cd"] = .01
    after = region.analyze_rows(rows, policies)
    columns = [*region.GROUPS["region"], "n_rows", "retained_rows", "row_coverage", "retention"]
    pd.testing.assert_frame_equal(before["region_metrics"][columns], after["region_metrics"][columns])
    assert before["point_summary"].iloc[0].FN == 2 and after["point_summary"].iloc[0].FN == 5
    # Equal scores do not trigger reranking: only the persisted booleans are consumed.
    assert before["point_summary"].iloc[0].retained_rows == after["point_summary"].iloc[0].retained_rows == 5


def test_conditions_are_not_merged_into_one_polar_or_geometry_id(sample):
    rows, policies = sample
    rows.loc[3, "Re"] = 2e5
    rows.loc[2, "Ncrit"] = 5.
    tables = region.analyze_rows(rows.iloc[::-1], policies)
    assert len(tables["polar_metrics"]) == 5 and len(tables["geometry_metrics"]) == 3
    assert tables["geometry_metrics"].set_index("geometry_id").loc["001", "n_rows"] == 4
    assert len(tables["region_metrics"].query("geometry_id == '001'")) == 4


def test_support_diagnostics_do_not_change_or_split_full_group_retention(sample):
    rows, policies = sample
    rows.loc[0, ["combined_outside_calibration_support", "risk_extrapolation_budget_0.1"]] = True
    tables = region.analyze_rows(rows, policies)
    flagged = tables["support_summary"].query("support_flag == 'risk_extrapolation_budget_0.1' and outside_or_flagged")
    assert flagged.iloc[0].n_rows == flagged.iloc[0].retained_rows == 1
    geometry = tables["geometry_metrics"].set_index("geometry_id").loc["001"]
    assert geometry.risk_extrapolation_rows == geometry.combined_outside_rows == 1
    assert geometry.retention == "partially_retained" and geometry.n_rows == 4


def test_all_referral_and_no_policies_preserve_baselines_and_empty_denominators(sample):
    rows, policies = sample
    rows[region.acceptance_column(policies[0])] = "False"
    policies[0].update(status="no_eligible_threshold", threshold=None)
    tables = region.analyze_rows(rows, policies)
    point = tables["point_summary"].iloc[0]
    assert point.retained_rows == 0 and point.baseline_retained_rows == 8
    assert pd.isna(point.conditional_risk) and pd.isna(point.Cd_rmse)
    assert tables["region_metrics"].retained_max_relative_error.isna().all()
    assert tables["region_metrics"].conditional_risk.isna().all()
    assert tables["region_summary"].region_accepted_group_max_relative_error_max.isna().all()
    empty = tables["support_summary"].query("support_flag == 'hard_referral' and outside_or_flagged").iloc[0]
    assert empty.n_rows == 0 and pd.isna(empty.conditional_risk)
    no_policy = region.analyze_rows(rows, [])
    pd.testing.assert_frame_equal(tables["point_baseline"], no_policy["point_baseline"])
    pd.testing.assert_frame_equal(tables["region_baseline"], no_policy["region_baseline"])
    assert no_policy["point_summary"].empty


@pytest.mark.parametrize("column,value", [("Alpha", np.nan), ("Re", np.inf), ("Re", 0.), ("Ncrit", -np.inf),
    ("actual_Cd", 0.), ("predicted_Cd", -1.), ("actual_Cl", np.nan), ("predicted_Cm", np.inf),
    ("geometry_id", None), ("geometry_id", " "), ("geometry_id", 1), ("partition", "risk_fit"),
    ("canonical_train_position", .5), ("fold_id", -1), ("raw_log_Cd_std", -1.),
    ("geometry_distance", np.inf), ("max_raw_geometry_percentile", 1.1), ("risk_budget_0.1", 1.1)])
def test_invalid_numeric_identity_phase_or_score_rejected(sample, column, value):
    rows, policies = sample
    if column == "geometry_id":
        rows[column] = rows[column].astype(object)
    elif column in ("fold_id", "canonical_train_position"):
        rows[column] = rows[column].astype(float)
    rows.loc[0, column] = value
    with pytest.raises(ValueError):
        region.analyze_rows(rows, policies)


@pytest.mark.parametrize("change", ["duplicate_row", "duplicate_position", "missing_column", "numeric_string", "cross_fold", "hard_accept", "unavailable_accept", "duplicate_policy"])
def test_invalid_alignment_or_policy_rejected(sample, change):
    rows, policies = sample
    if change == "duplicate_row":
        rows.loc[1, region.ra.KEYS] = rows.loc[0, region.ra.KEYS].to_numpy()
    elif change == "duplicate_position":
        rows.loc[1, "canonical_train_position"] = 0
    elif change == "missing_column":
        rows = rows.drop(columns="geometry_id")
    elif change == "numeric_string":
        rows["actual_Cl"] = "1"
    elif change == "cross_fold":
        rows.loc[0, "fold_id"] = 8
    elif change == "hard_accept":
        rows.loc[0, "hard_referral"] = True
    elif change == "unavailable_accept":
        policies[0].update(status="no_eligible_threshold", threshold=None)
    else:
        policies = policies * 2
    with pytest.raises(ValueError):
        region.analyze_rows(rows, policies)


def test_streamed_tables_equal_in_memory_tables(sample):
    expected = region.analyze_rows(*sample)
    streamed = {}
    compact = region.analyze_rows(*sample, emit=lambda name, frame: streamed.setdefault(name, []).append(frame))
    assert set(compact) == {"point_summary", "region_summary", "support_summary"}
    for name, frames in streamed.items():
        pd.testing.assert_frame_equal(pd.concat(frames, ignore_index=True), expected[name])
    for name, frame in compact.items():
        pd.testing.assert_frame_equal(frame, expected[name])


@pytest.fixture
def frozen_run(tmp_path, monkeypatch, sample):
    """Miniature authenticated archive; only population constants shrink, never the 72-policy grid."""
    rows = sample[0].iloc[[0, 1, 4, 5, 6, 7]].copy().reset_index(drop=True)
    rows["canonical_train_position"], rows["fold_id"] = np.arange(6), np.repeat([0, 1, 2], 2)
    rows = rows.drop(columns=region.acceptance_column(sample[1][0]))
    policies = [dict(fold_id=f, method=m, Cd_relative_error_budget=b, empirical_risk_cap=c,
                     status="selected", threshold=.5) for f in range(3) for m in region.METHODS
                for b in region.rc.BUDGETS for c in region.rc.RISK_CAPS]
    for p in policies:
        rows[region.acceptance_column(p)] = [True, False] * 3
    source = tmp_path / "conditional-risk"
    source.mkdir()
    rows.to_csv(source / "audit_rows.csv", index=False)
    rows[region.IDENTITY].to_csv(source / "partitions.csv", index=False)
    identities = {str(f): {"audit": {"n_rows": 2, "n_geometries": 1, "geometry_ids": list(g.geometry_id.unique()),
                                    "row_sha256": region.ra._row_hash(g)}} for f, g in rows.groupby("fold_id")}
    region.rc._json(source / "partitions.json", identities)
    plan = {"status": "development_only", "source": {"source_sha256": region.SOURCE_SHA256},
            "inputs": {}, "implementation_sha256": {}, "partition_sha256": {
                name: region.ra._digest(source / name) for name in ("partitions.csv", "partitions.json")}}
    region.rc._json(source / "frozen_plan.json", plan)
    selected = {"status": "development_only", "policies": policies,
                "frozen_artifact_sha256": {"frozen_plan.json": region.ra._digest(source / "frozen_plan.json")}}
    region.rc._json(source / "selected_policies.json", selected)
    summaries = [{**p, "row_sha256": identities[str(p["fold_id"])]["audit"]["row_sha256"]} for p in policies]
    for name in ("audit_summary", "full_row_summary", "audit_baseline"):
        pd.DataFrame(summaries).to_csv(source / f"{name}.csv", index=False)
    report = {**plan, "status": "complete_development_only", "surrogate_fits": 0, "solver_runs": 0,
        "qualified_confidence": False, "production_policy_recommendation": None, "holdouts_scored": False,
        "n_rows": 6, "n_geometries": 3, "n_policies": 72, "audit_summary": summaries,
        "artifact_sha256": {p.name: region.ra._digest(p) for p in source.iterdir()}}
    region.rc._json(source / "summary.json", report)
    region.rc._json(tmp_path / "cloud-validation.json", {"status": "execution_completed", "surrogate_fits": 0,
        "solver_runs": 0, "source_sha256": "a" * 64})
    monkeypatch.setattr(region, "FULL_ROWS", 6)
    monkeypatch.setattr(region, "FULL_GEOMETRIES", 3)
    monkeypatch.setattr(region, "AUDIT_ROWS", (2, 2, 2))
    monkeypatch.setattr(region, "AUDIT_GEOMETRIES", (1, 1, 1))
    return source, rows, policies, report


def test_all72_authenticated_roundtrip_artifacts_and_trace(frozen_run, tmp_path):
    source, rows, policies, _ = frozen_run
    output = tmp_path / "diagnostic"
    tables, report = region.run_analysis(source, output, require_source_sha256="a" * 64)
    assert len(tables["point_summary"]) == len(tables["region_summary"]) == report["n_policies"] == 72
    assert report["n_audit_rows"] == 6 and report["n_audit_geometries"] == 3
    assert report["diagnostic_only"] and report["region_policy_implemented"] is False
    assert report["surrogate_fits"] == report["risk_fits"] == report["solver_runs"] == 0
    assert report["qualified_confidence"] is False and report["production_policy_recommendation"] is None
    assert report["source_trace"]["summary_sha256"] == region.ra._digest(source / "summary.json")
    for name, digest in report["artifact_sha256"].items():
        assert region.ra._digest(output / name) == digest
        assert len(pd.read_csv(output / name)) == report["table_rows"][name.removesuffix(".csv")]
    assert len(pd.read_csv(output / "point_baseline.csv")) == 9
    failures = pd.read_csv(output / "failures_diagnostic.csv")
    assert set(failures.grouping) == {"region", "polar", "geometry"}
    assert json.loads((output / "summary.json").read_text())["status"] == "complete_diagnostic_only"


@pytest.mark.parametrize("change", ["source_hash", "phase", "fits", "holdouts", "count", "artifact", "identity", "fold_hash", "policy_hash", "missing_digest"])
def test_source_contract_rejects_before_output(frozen_run, tmp_path, change):
    source, rows, _, report = frozen_run
    if change == "source_hash":
        report["source"]["source_sha256"] = "b" * 64
    elif change == "phase":
        report["status"] = "development_only"
    elif change == "fits":
        report["surrogate_fits"] = 1
    elif change == "holdouts":
        report["holdouts_scored"] = True
    elif change == "count":
        report["n_policies"] = 71
    elif change in ("artifact", "identity"):
        rows.loc[0, "Alpha"] = -9.
        rows.to_csv(source / "audit_rows.csv", index=False)
        if change == "identity":
            report["artifact_sha256"]["audit_rows.csv"] = region.ra._digest(source / "audit_rows.csv")
    elif change == "fold_hash":
        report["audit_summary"][0]["row_sha256"] = "b" * 64
    elif change == "policy_hash":
        report["audit_summary"][0]["threshold"] = .75
    else:
        del report["artifact_sha256"]["audit_rows.csv"]
    (source / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        region.run_analysis(source, tmp_path / "absent-output")
    assert not (tmp_path / "absent-output").exists()


def test_optional_conditional_source_sha_requirement(frozen_run, tmp_path):
    source = frozen_run[0]
    with pytest.raises(ValueError, match="source SHA256"):
        region.load_run(source, require_source_sha256="b" * 64)
    (tmp_path / "cloud-validation.json").unlink()
    assert region.load_run(source)[2]["cloud_validation"] is None
    with pytest.raises(ValueError, match="source SHA256"):
        region.load_run(source, require_source_sha256="a" * 64)


def test_csv_boolean_tokens_cannot_be_silently_coerced(frozen_run):
    source, rows, policies, report = frozen_run
    rows[region.acceptance_column(policies[0])] = "FALSE"
    rows.to_csv(source / "audit_rows.csv", index=False)
    report["artifact_sha256"]["audit_rows.csv"] = region.ra._digest(source / "audit_rows.csv")
    (source / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="boolean"):
        region.load_run(source)


@pytest.mark.parametrize("symlink", [False, True])
def test_fresh_output_guard_precedes_source_reads(tmp_path, symlink):
    output = tmp_path / "exists"
    output.symlink_to(tmp_path / "absent-target") if symlink else output.mkdir()
    with pytest.raises(ValueError, match="fresh"):
        region.run_analysis(tmp_path / "missing-source", output)
