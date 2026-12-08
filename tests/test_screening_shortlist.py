"""Synthetic tests intended for cloud CPU execution only; no models or solver fixtures."""

import json

import numpy as np
import pandas as pd
import pytest

from src.training import screening_shortlist as demo


@pytest.fixture
def sample():
    identities, all_rows, audit_rows = {}, [], []
    for fold in range(3):
        evaluation = [f"{fold}-{i:03d}" for i in range(48)]
        shuffled = np.random.default_rng(demo.rc.PARTITION_SEED + fold).permutation(evaluation).tolist()
        audit = sorted(shuffled[24:])
        identities[str(fold)] = {"audit": {"geometry_ids": audit, "n_geometries": 24},
            "source_partitions": {"evaluation": {"geometry_ids": evaluation},
                                  "fit": {"geometry_ids": []}, "stopping": {"geometry_ids": []}}}
        for geometry_id in evaluation:
            phase = "audit" if geometry_id in audit else "risk_fit" if geometry_id in shuffled[:12] else "threshold_calibration"
            for alpha in demo.ALPHAS:
                row = dict(geometry_id=geometry_id, Alpha=float(alpha), Re=200000., Ncrit=9.,
                           fold_id=fold, canonical_train_position=len(all_rows), partition=phase)
                all_rows.append(row)
                if phase == "audit":
                    rank = audit.index(geometry_id)
                    audit_rows.append({**row, "predicted_Cl": 25. - rank, "predicted_Cd": 1., "predicted_Cm": -.02,
                        "actual_Cl": 25. - rank, "actual_Cd": 1., "actual_Cm": -.03,
                        "raw_log_Cd_std": .01, "geometry_distance": .5, demo.RISK: rank / 24,
                        "hard_referral": False, demo.EXTRAP: False, "accept_learned_budget_0.2_cap_0.05": True})
    rows, parts = pd.DataFrame(audit_rows), pd.DataFrame(all_rows)
    for fold in range(3):
        frame = rows.loc[rows.fold_id.eq(fold)]
        identities[str(fold)]["audit"].update(n_rows=len(frame), row_sha256=demo.ra._row_hash(frame))
    return rows, identities, parts


def _refresh(source):
    summary = json.loads((source / "summary.json").read_text())
    summary["artifact_sha256"] = {p.name: demo.ra._digest(p) for p in source.iterdir() if p.name != "summary.json"}
    (source / "summary.json").write_text(json.dumps(summary))


@pytest.fixture
def frozen_run(tmp_path, monkeypatch, sample):
    rows, identities, parts = sample
    source = tmp_path / "conditional-risk"
    source.mkdir()
    rows.to_csv(source / "audit_rows.csv", index=False)
    parts.to_csv(source / "partitions.csv", index=False)
    demo.rc._json(source / "partitions.json", identities)
    plan = {"status": "development_only", "configuration": demo.rc.CONFIGURATION,
            "source": {"source_sha256": demo.SOURCE_SHA256}, "inputs": {}, "implementation_sha256": {},
            "partition_sha256": {n: demo.ra._digest(source / n) for n in ("partitions.csv", "partitions.json")}}
    demo.rc._json(source / "frozen_plan.json", plan)
    demo.rc._json(source / "selected_policies.json", {})
    for name in ("audit_summary.csv", "audit_baseline.csv", "full_row_summary.csv"):
        pd.DataFrame({"unused_past_error": [999]}).to_csv(source / name, index=False)
    summary = {**plan, "status": "complete_development_only", "surrogate_fits": 0, "solver_runs": 0,
        "holdouts_scored": False, "qualified_confidence": False, "production_policy_recommendation": None,
        "n_rows": len(parts), "n_geometries": parts.geometry_id.nunique(), "n_policies": 72}
    demo.rc._json(source / "summary.json", summary)
    _refresh(source)
    demo.rc._json(tmp_path / "cloud-validation.json", {"status": "execution_completed", "source_sha256": demo.CLOUD_SHA256,
        "surrogate_fits": 0, "solver_runs": 0, "audit_geometry_ids_match_previous_study": True})
    monkeypatch.setattr(demo, "FULL_ROWS", len(parts))
    monkeypatch.setattr(demo, "FULL_GEOMETRIES", parts.geometry_id.nunique())
    monkeypatch.setattr(demo, "AUDIT_ROWS", (72, 72, 72))
    monkeypatch.setattr(demo, "AUDIT_GEOMETRIES", (24, 24, 24))
    return source, rows, identities


def _evaluate(rows, identities):
    candidates, cells, shortlists = demo.freeze_pools(rows, identities)
    metrics, confirmed = demo.evaluate(candidates, cells, shortlists, rows[demo.JOIN + demo.ACTUAL])
    return candidates, cells, shortlists, metrics, confirmed


@pytest.mark.parametrize("column,value", [("Alpha", 5.000000001), ("Re", 200000.00000001), ("Ncrit", 1.)])
def test_exact_conditions_missing_ids_and_no_unsupported_fallback(sample, column, value):
    rows, identities, _ = sample
    indices = rows.index[rows.fold_id.eq(0) & rows.Alpha.eq(5)][:5]
    missing = sorted(rows.loc[indices, "geometry_id"])
    rows.loc[indices, column] = value
    candidates, cells, lists, metrics, _ = _evaluate(rows, identities)
    cell = next(c for c in cells if c["cell_id"] == "fold_0_alpha_5")
    assert cell["status"] == "unsupported_minimum_pool" and cell["n_available"] == 19
    assert cell["missing_geometry_ids"] == missing and all(not ids for ids in lists[cell["cell_id"]].values())
    assert len(cells) == 9 and len(metrics) == 27 and len(candidates) == 211
    unsupported = metrics.loc[metrics.cell_id.eq(cell["cell_id"])]
    assert unsupported.recall.isna().all() and unsupported.best_score_regret.isna().all()
    assert all(c["n_available"] == 24 for c in cells if c is not cell)


def test_signed_negative_lift_and_uncertain_winner_outside_window_remain_visible(sample):
    rows, identities, _ = sample
    last_id = identities["0"]["audit"]["geometry_ids"][-1]
    mask = rows.geometry_id.eq(last_id) & rows.Alpha.eq(5)
    rows.loc[mask, ["predicted_Cl", "actual_Cl", demo.RISK]] = [-2., 1000., 1.]
    rows.loc[mask, "hard_referral"] = True
    candidates, _, _, metrics, _ = _evaluate(rows, identities)
    candidate = candidates.loc[candidates.geometry_id.eq(last_id) & candidates.Alpha.eq(5)].iloc[0]
    assert candidate.predicted_score == -2 and candidate.predicted_rank == 24 and candidate.outside_contender_window
    assert candidate.deferred_review and candidate.mandatory_reference_review and not candidate.cfd_approved
    assert not any(candidate[f"selected_{m}"] for m in demo.METHODS)
    results = metrics.loc[metrics.cell_id.eq("fold_0_alpha_5")]
    assert not results.best_reference_capture.any() and results.best_score_regret.gt(0).all()
    assert all(ids == [last_id] for ids in results.reference_best_ids)


def test_r10_fixed_priority_never_acceptance_or_truth(sample):
    rows, identities, _ = sample
    candidates, _, _ = demo.freeze_pools(rows, identities)
    ids = candidates.loc[candidates.cell_id.eq("fold_0_alpha_5"), "geometry_id"].tolist()
    rows[demo.RISK] = .2
    for rank, hard, extrap, risk, spread in [(20, True, False, 0., 0.), (19, False, True, 0., 0.),
            (18, False, False, .9, 0.), (17, False, False, .8, 5.), (16, False, False, .8, 4.)]:
        mask = rows.geometry_id.eq(ids[rank - 1]) & rows.Alpha.eq(5)
        rows.loc[mask, ["hard_referral", demo.EXTRAP, demo.RISK, "raw_log_Cd_std"]] = [hard, extrap, risk, spread]
    before, _, lists = demo.freeze_pools(rows, identities)
    assert lists["fold_0_alpha_5"]["R10"] == ids[:5] + [ids[i - 1] for i in (20, 19, 18, 17, 16)]
    assert lists["fold_0_alpha_5"]["S10"] == ids[:10]
    rows[demo.ACTUAL] = np.nan
    rows["accept_learned_budget_0.2_cap_0.05"] = False
    rows["prior_error"], rows["accept_bad_policy"] = np.inf, "poison"
    after, _, new_lists = demo.freeze_pools(rows.iloc[::-1], identities)
    assert lists == new_lists
    pd.testing.assert_frame_equal(before, after)
    assert not any(c.startswith(("actual_", "accept_", "prior_")) for c in before)


def test_reference_top5_confusion_and_matched_review_control(sample):
    rows, identities, _ = sample
    first = identities["0"]["audit"]["geometry_ids"][0]
    rows.loc[rows.geometry_id.eq(first) & rows.Alpha.eq(5), "actual_Cl"] = -100.
    _, _, _, metrics, confirmed = _evaluate(rows, identities)
    results = metrics.loc[metrics.cell_id.eq("fold_0_alpha_5")].set_index("method")
    assert results.loc["S5", ["TP", "FP", "FN"]].tolist() == [4, 1, 1]
    assert results.loc["S5", "precision"] == results.loc["S5", "recall"] == .8
    assert results.loc["S10", ["TP", "FP", "FN"]].tolist() == [5, 5, 0]
    assert results.loc["S10", "precision"] == .5 and results.loc["S10", "recall"] == 1
    assert results.loc["S10", "mean_top5_regret"] == results.loc["S10", "best_score_regret"] == 0
    assert results.reviews_required.to_dict() == {"S5": 5, "S10": 10, "R10": 10}
    assert results.initial_reference_lookups_not_requested.to_dict() == {"S5": 19, "S10": 14, "R10": 14}
    assert results.baseline_reference_lookups.eq(24).all()
    assert len(confirmed) == 135 and confirmed.label_notice.eq(demo.LABEL_NOTICE).all()
    assert not confirmed.cfd_approved.any()


def test_exact_ties_deterministic_boundaries_and_constant_spearman(sample):
    rows, identities, _ = sample
    rows["predicted_Cl"], rows["actual_Cl"] = 1., 1.
    candidates, cells, lists, metrics, _ = _evaluate(rows.iloc[::-1], identities)
    expected = identities["0"]["audit"]["geometry_ids"][:5]
    assert lists["fold_0_alpha_5"]["S5"] == expected
    assert all(c["predicted_ties"]["boundaries"][str(k)]["crosses_boundary"] for c in cells for k in (5, 10, 20))
    assert all(c["predicted_ties"]["tied_rows"] == 24 for c in cells)
    assert all(t["boundaries"]["5"]["crosses_boundary"] for t in metrics.reference_ties)
    assert metrics.full_pool_spearman.isna().all() and metrics.best_reference_capture.all()
    assert metrics.mean_top5_regret.eq(0).all() and len(candidates) == 216


def test_equal_reference_optimum_capture_is_not_deterministic_id_capture(sample):
    rows, identities, _ = sample
    rows["predicted_Cl"] *= -1
    rows["actual_Cl"] = 1.
    _, _, _, metrics, _ = _evaluate(rows, identities)
    s5 = metrics.loc[metrics.method.eq("S5")]
    assert s5.recall.eq(0).all() and s5.best_reference_capture.all()
    assert s5.best_score_regret.eq(0).all() and s5.mean_top5_regret.eq(0).all()


def test_spearman_uses_average_ties_not_id_broken_ordinal_ranks(sample):
    rows, identities, _ = sample
    scores = {name: float(i // 2) for spec in identities.values() for i, name in enumerate(spec["audit"]["geometry_ids"])}
    rows["predicted_Cl"] = rows.geometry_id.map(scores)
    rows["actual_Cl"] = -rows.predicted_Cl
    _, _, _, metrics, _ = _evaluate(rows, identities)
    assert metrics.full_pool_spearman.to_numpy() == pytest.approx(np.full(27, -1.))


def test_csv_preserves_string_ids_and_strict_boolean_tokens(tmp_path, sample):
    rows = sample[0][demo.ALLOWLIST].iloc[:3].copy()
    rows["geometry_id"] = ["001", "1", "NA"]
    rows["hard_referral"] = [True, False, True]
    path = tmp_path / "rows.csv"
    rows.to_csv(path, index=False)
    loaded = demo._predictions(demo._read_csv(path, demo.ALLOWLIST))
    assert loaded.geometry_id.tolist() == ["001", "1", "NA"]
    assert loaded.hard_referral.tolist() == [True, False, True]


@pytest.mark.parametrize("column,value", [("predicted_Cl", np.nan), ("predicted_Cm", np.inf),
    ("predicted_Cd", 0.), ("predicted_Cd", -1.), (demo.RISK, 1.01), (demo.RISK, -.1),
    ("raw_log_Cd_std", -1.), ("geometry_distance", np.inf), ("hard_referral", "false"),
    (demo.EXTRAP, "0"), ("hard_referral", 1), ("geometry_id", 1), ("geometry_id", " "),
    ("canonical_train_position", .5), ("fold_id", 3), ("partition", "risk_fit")])
def test_invalid_evidence_fails_entire_report_without_row_drop(sample, column, value):
    rows, identities, _ = sample
    rows[column] = rows[column].astype(object) if column in [*demo.FLAGS, "geometry_id"] else rows[column]
    if column == "canonical_train_position":
        rows[column] = rows[column].astype(float)
    rows.loc[rows.index[0], column] = value
    with pytest.raises(ValueError):
        demo.freeze_pools(rows, identities)


@pytest.mark.parametrize("change", ["duplicate_key", "duplicate_position", "missing_prediction", "overflow"])
def test_key_and_prediction_validation(sample, change):
    rows, identities, _ = sample
    if change == "duplicate_key":
        rows.loc[1, demo.ra.KEYS] = rows.loc[0, demo.ra.KEYS].to_numpy()
    elif change == "duplicate_position":
        rows.loc[1, "canonical_train_position"] = rows.loc[0, "canonical_train_position"]
    elif change == "missing_prediction":
        rows = rows.drop(columns="predicted_Cm")
    else:
        rows.loc[0, ["predicted_Cl", "predicted_Cd"]] = [1e308, 1e-308]
    with pytest.raises(ValueError):
        demo.freeze_pools(rows, identities)


@pytest.mark.parametrize("change", ["position", "condition", "missing", "duplicate", "zero_cd", "nonfinite_cm"])
def test_exact_reference_join_and_all_label_validation(sample, change):
    rows, identities, _ = sample
    candidates, cells, lists = demo.freeze_pools(rows, identities)
    truth = rows[demo.JOIN + demo.ACTUAL].copy()
    if change == "position":
        truth.loc[0, "canonical_train_position"] = 10000
    elif change == "condition":
        truth.loc[0, "Alpha"] += 1e-10
    elif change == "missing":
        truth = truth.iloc[1:]
    elif change == "duplicate":
        truth = pd.concat([truth, truth.iloc[:1]], ignore_index=True)
    else:
        truth.loc[0, "actual_Cd" if change == "zero_cd" else "actual_Cm"] = 0 if change == "zero_cd" else np.inf
    with pytest.raises(ValueError):
        demo.evaluate(candidates, cells, lists, truth)


def test_authenticated_roundtrip_freezes_every_cell_before_truth_read(frozen_run, tmp_path, monkeypatch):
    source, _, _ = frozen_run
    output = tmp_path / "demo"
    read_csv, calls = demo.pd.read_csv, []

    def checked_read(path, **kwargs):
        columns = kwargs["usecols"]
        calls.append(list(columns))
        if any(c.startswith("actual_") for c in columns):
            assert columns == demo.JOIN + demo.ACTUAL
            plan = json.loads((output / "plan.json").read_text())
            lists = json.loads((output / "shortlists.json").read_text())
            receipt = json.loads((output / "freeze_receipt.json").read_text())
            assert len(plan["cells"]) == len(lists) == 9
            assert plan["shortlists"] == lists
            assert {c["Alpha"] for c in plan["cells"]} == {4, 5, 6}
            assert all(len(c["pool_geometry_ids"]) == len(c["canonical_train_positions"]) == 24 for c in plan["cells"])
            for name, digest in receipt["artifact_sha256"].items():
                assert demo.ra._digest(output / name) == digest
        elif path.name == "audit_rows.csv":
            assert columns == demo.ALLOWLIST and not output.exists()
        return read_csv(path, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("A truth/error-loading helper was used")

    monkeypatch.setattr(demo.pd, "read_csv", checked_read)
    monkeypatch.setattr(demo.ra, "load_train", forbidden)
    monkeypatch.setattr(demo.ra, "error_metrics", forbidden)
    monkeypatch.setattr(demo.rc, "diagnostics", forbidden)
    before = demo._fingerprints(source)
    tables, report = demo.run_demo(source, output)
    assert calls == [demo.ALLOWLIST, demo.IDENTITY, demo.JOIN + demo.ACTUAL]
    assert demo._fingerprints(source) == before
    assert set(tables) == {"candidates", "cells", "deferred_review", "evaluation", "reference_confirmed_shortlist"}
    assert report["n_cells"] == report["n_supported_cells"] == 9 and report["n_evaluations"] == 27
    assert report["status"] == "complete_development_only" and not report["qualified_confidence"]
    assert report["model_fits"] == report["solver_runs"] == report["inference_calls"] == 0
    assert report["production_recommendation"] is None and not report["holdouts_scored"]
    assert report["matched_query_rows"] == report["n_audit_rows"] == 216
    assert report["matched_query_distinct_geometries"] == report["n_audit_geometries"] == 72
    assert set(report["execution_seconds"]) == {"loading", "ranking_and_freezing", "reference_evaluation"}
    for name, digest in json.loads((output / "artifact_hashes.json").read_text()).items():
        assert demo.ra._digest(output / name) == digest
    assert set(report["pre_reference_sha256"]) == {"plan.json", "candidates.csv", "shortlists.json",
                                                   "cells.csv", "deferred_review.csv", "freeze_receipt.json"}


def test_changed_audit_labels_leave_frozen_memberships_identical(frozen_run, tmp_path):
    source, rows, _ = frozen_run
    first, second = tmp_path / "first", tmp_path / "second"
    tables, _ = demo.run_demo(source, first)
    rows["actual_Cl"] *= -10
    rows["accept_learned_budget_0.2_cap_0.05"] = False
    rows.to_csv(source / "audit_rows.csv", index=False)
    _refresh(source)
    changed, _ = demo.run_demo(source, second)
    assert (first / "shortlists.json").read_bytes() == (second / "shortlists.json").read_bytes()
    assert (first / "candidates.csv").read_bytes() == (second / "candidates.csv").read_bytes()
    assert not tables["evaluation"].equals(changed["evaluation"])


@pytest.mark.parametrize("change", ["hash", "summary", "source_hash", "cloud", "missing_prediction", "row_hash", "position"])
def test_source_integrity_and_missing_predictions_fail_before_output(frozen_run, tmp_path, change):
    source, rows, identities = frozen_run
    if change in ("hash", "missing_prediction", "position"):
        if change == "missing_prediction":
            rows = rows.drop(columns="predicted_Cm")
        else:
            rows.loc[0, "canonical_train_position"] = 10000
        rows.to_csv(source / "audit_rows.csv", index=False)
        if change != "hash":
            _refresh(source)
    elif change == "row_hash":
        identities["0"]["audit"]["row_sha256"] = "0" * 64
        (source / "partitions.json").write_text(json.dumps(identities))
        plan = json.loads((source / "frozen_plan.json").read_text())
        plan["partition_sha256"]["partitions.json"] = demo.ra._digest(source / "partitions.json")
        (source / "frozen_plan.json").write_text(json.dumps(plan))
        summary = json.loads((source / "summary.json").read_text())
        summary["partition_sha256"] = plan["partition_sha256"]
        (source / "summary.json").write_text(json.dumps(summary))
        _refresh(source)
    else:
        path = source / "summary.json" if change in ("summary", "source_hash") else source.parent / "cloud-validation.json"
        metadata = json.loads(path.read_text())
        if change == "source_hash":
            metadata["source"]["source_sha256"] = "0" * 64
        else:
            metadata["status"] = "not_complete"
        path.write_text(json.dumps(metadata))
    output = tmp_path / "bad"
    with pytest.raises(ValueError):
        demo.run_demo(source, output)
    assert not output.exists()


def test_source_mutation_at_truth_read_cannot_publish_completion(frozen_run, tmp_path, monkeypatch):
    source, _, _ = frozen_run
    read_csv = demo.pd.read_csv

    def mutate(path, **kwargs):
        table = read_csv(path, **kwargs)
        if "actual_Cd" in kwargs["usecols"]:
            with path.open("a") as stream:
                stream.write("\n")
        return table

    monkeypatch.setattr(demo.pd, "read_csv", mutate)
    output = tmp_path / "mutated"
    with pytest.raises(ValueError, match="Source changed"):
        demo.run_demo(source, output)
    assert (output / "freeze_receipt.json").exists() and not (output / "summary.json").exists()


def test_fresh_directory_guard_precedes_all_source_loading(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("Fresh-directory validation did not run first")

    monkeypatch.setattr(demo, "_load_predictions", forbidden)
    for output in (tmp_path, tmp_path / "source" / "nested"):
        with pytest.raises(ValueError, match="fresh"):
            demo.run_demo(tmp_path / "source", output)


def test_all_nine_unsupported_cells_retained_without_guessed_scores(sample):
    rows, identities, _ = sample
    rows["Re"] = 100000.
    candidates, cells, lists, metrics, confirmed = _evaluate(rows, identities)
    assert candidates.empty and confirmed.empty and len(cells) == 9 and len(metrics) == 27
    assert all(c["status"] == "unsupported_minimum_pool" and len(c["missing_geometry_ids"]) == 24 for c in cells)
    assert all(not ids for methods in lists.values() for ids in methods.values())
    assert metrics.status.eq("unsupported_minimum_pool").all()
    assert "recall" not in metrics or metrics.recall.isna().all()
