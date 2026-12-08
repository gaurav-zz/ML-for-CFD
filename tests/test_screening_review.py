"""Review-only cache and external referral isolation."""

import hashlib
import json

import pytest

from src import screening_review as review


@pytest.fixture
def frozen_csv(monkeypatch):
    value = (b"cell_id,geometry_id,partition,Alpha,Re,Ncrit,predicted_Cl,predicted_Cd,predicted_Cm,"
             b"predicted_score,predicted_rank\nfold_0_alpha_4,mh116-il - MH 116  9.84%,audit,4,200000,9,.9,.01,-.1,90,1\n")
    monkeypatch.setattr(review, "CACHE_SHA256", hashlib.sha256(value).hexdigest())
    return value


def receipt(*cases):
    return json.dumps({"schema_version": 1, "cases": cases}).encode()


def cal(case, status="prepared", blockers=()):
    evidence = {name: {"path": f"{case}/{name}.json", "sha256": "a" * 64, "n_rows": 57}
                for name in ("coordinate_table", "lift_moment_run")} if status == "prepared" else {}
    return {"case_id": case, "status": status, "blockers": list(blockers), "evidence": evidence}


def test_mixed_batch_keeps_cached_hit_and_isolates_blocked_and_missing_cases(frozen_csv):
    payload = review.demo_requests()
    report = review.review_batch(payload, cached_csv=frozen_csv, cal_receipt=receipt(
        cal("cal2263m_clean"), cal("cal4014l_clean", "blocked", ["Ambiguous measured table"])))
    cached, miss, prepared, missing, blocked = report["results"]
    assert cached["status"] == "cached_development_estimate"
    assert cached["cached_estimate"] == {"conditions": {"Alpha": 4., "Re": 200000., "Ncrit": 9., "Mach": None},
        "Cl": .9, "Cd": .01, "Cm": -.1, "signed_LD": 90., "historical_cell_rank": 1,
        "evidence": "frozen_within_corpus_out_of_fold_prediction_not_reference_truth", "new_rank_assigned": False}
    assert [row["status"] for row in (miss, prepared, missing, blocked)] == [
        "reference_needed", "reference_review", "reference_pending", "reference_preparation_failed"]
    pointers = prepared["preparation_evidence"]
    assert not pointers["artifact_files_checked_by_cli"] and pointers["reported_artifacts"]["lift_moment_run"]["n_rows"] == 57
    assert "Ambiguous measured table" in blocked["blockers"]
    assert all(row["cached_estimate"] is None for row in (miss, prepared, missing, blocked))
    assert all(not row["novelty_qualified"] and not row["automatic_simulation_approved"] for row in report["results"])
    assert report["verified_unseen_cases"] == report["inference_calls"] == report["model_fits"] == report["solver_runs"] == 0


def test_duplicate_and_malformed_receipt_entries_fail_only_for_their_case(frozen_csv):
    prepared = cal("cal2263m_clean")
    result = review.review_batch(review.demo_requests(), cached_csv=frozen_csv, cal_receipt=receipt(
        prepared, prepared, {**cal("cal1215j_clean"), "blockers": "invalid"},
        {**cal("cal4014l_clean"), "novelty_qualified": True, "automatic_simulation_approved": True}))
    first, _, duplicate, malformed, valid = result["results"]
    assert first["status"] == "cached_development_estimate"
    assert duplicate["status"] == malformed["status"] == "reference_pending"
    assert valid["status"] == "reference_review" and not valid["novelty_qualified"]
    assert not valid["automatic_simulation_approved"]


def test_tampered_cache_and_invalid_cal_json_are_not_reused(frozen_csv):
    report = review.review_batch(review.demo_requests(), cached_csv=frozen_csv + b"\n", cal_receipt=b"invalid")
    assert report["counts"] == {"reference_needed": 2, "reference_pending": 3}
    assert "exact frozen" in report["results"][0]["blockers"][0]
    assert "valid schema_version" in report["results"][2]["blockers"][0]


def test_prepared_receipt_needs_both_valid_artifact_pointers():
    bad = cal("cal2263m_clean")
    bad["evidence"]["coordinate_table"]["path"] = "../outside.json"
    no_artifacts = {**cal("cal1215j_clean"), "evidence": {}}
    result = review.review_batch(review.demo_requests(), cal_receipt=receipt(bad, no_artifacts, cal("cal4014l_clean")))
    assert [row["status"] for row in result["results"][2:]] == ["reference_pending", "reference_pending", "reference_review"]


def test_cache_key_or_conditions_cannot_be_overridden_and_invalid_rows_stay_visible(frozen_csv):
    payload = review.demo_requests()
    payload["requests"][1] = {**payload["requests"][0], "request_id": "override", "Mach": 0}
    payload["requests"].insert(0, [])
    payload["requests"].extend([
        {"kind": "external_reference", "request_id": "repeated", "case_id": "cal4014l_clean"},
        {"kind": "external_reference", "request_id": "repeated", "case_id": "cal1215j_clean"},
    ])
    results = review.review_batch(payload, cached_csv=frozen_csv)["results"]
    assert [row["position"] for row in results] == list(range(len(payload["requests"])))
    assert results[1]["status"] == "cached_development_estimate"
    assert all(results[index]["status"] == "invalid_request" for index in (0, 2, -1, -2))


def test_case_dispositions_and_unknown_case():
    payload = {"schema_version": 1, "requests": [
        {"kind": "external_reference", "request_id": case, "case_id": case}
        for case in ("e387_e_clean", "dawn_one_hale_03mod", "selig_s9104", "not-a-case")
    ]}
    result = review.review_batch(payload)
    assert [row["status"] for row in result["results"]] == ["parked", "backup", "excluded", "out_of_scope"]


def test_cli_does_not_overwrite_an_existing_report(monkeypatch, tmp_path):
    path = tmp_path / "review.json"
    path.write_text("keep me")
    monkeypatch.setattr("sys.argv", ["screening_review", "--demo", "--output", str(path)])
    with pytest.raises(SystemExit) as error:
        review.main()
    assert error.value.code == 2 and path.read_text() == "keep me"
