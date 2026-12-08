"""Synthetic reference-first interface tests, intended for cloud CPU execution."""

from copy import deepcopy
import json

import joblib
import numpy as np
import pytest

from src import screening as screen


class SavedModel:
    def predict(self, features):
        return np.column_stack((features.max_thickness + .7,
                                np.full(len(features), -4.), np.full(len(features), -.02)))


@pytest.fixture
def payload():
    geometries, requests = [], []
    for i in range(20):
        geometry_id = f"g{i:02d}"
        geometries.append({"geometry_id": geometry_id, "geometry": {"format": "inline",
            "upper": [[0., 0.], [.1, .03], [.5, .06+i*.001], [.9, .02], [1., 0.]],
            "lower": [[0., 0.], [.1, -.02], [.5, -.04], [.9, -.01], [1., 0.]]}})
        requests.append({"request_id": f"r{i:02d}", "query_id": "q5", "geometry_id": geometry_id,
                         "Alpha": 5., "Re": 200000., "Ncrit": 9., "Mach": 0.})
    return {"schema_version": 1, "conventions": dict(screen.CONVENTIONS), "geometries": geometries, "requests": requests}


@pytest.fixture
def reference(payload, tmp_path):
    _, information = screen.prepare_geometry(payload["geometries"][0], tmp_path)
    return {"schema_version": 1, "records": [{"geometry_sha256": information["geometry_sha256"],
        "conventions": dict(screen.CONVENTIONS), "Alpha": 5., "Re": 200000., "Ncrit": 9., "Mach": 0.,
        "Cl": 2., "Cd": .01, "Cm": -.02, "source_url": "https://example.org/synthetic-fixture",
        "reference_id": "fixture-v1", "kind": "synthetic_fixture"}]}


def loader():
    return [SavedModel()] * 3, {"fold": 0, "experimental_unpromoted": True}


def test_reference_first_only_unmatched_requests_reach_model(payload, reference):
    calls = []

    class Observed(SavedModel):
        def predict(self, features):
            calls.append(features.copy())
            return super().predict(features)

    result = screen.screen_batch(payload, references=reference, model_loader=lambda: ([Observed()] * 3, {"fold": 0}))
    assert result["n_requests"] == 20 and result["reference_cache_hits"] == 1 and result["surrogate_estimates"] == 19
    assert len(calls) == 3 and all(len(c) == 19 for c in calls)
    first = result["results"][0]
    assert first["status"] == "cached_reference" and first["signed_LD"] == 200 and first["rank"] == 1
    assert first["reference_kind"] == "synthetic_fixture" and not first["reference_data_independently_verified"]
    assert result["queries"]["q5"]["mixed_evidence_pool"]
    assert sum(r["shortlisted"] for r in result["results"]) == 5
    assert sum(r["initial_review"] for r in result["results"]) == 10
    assert sum(r["deferred"] for r in result["results"]) == 10
    assert all(r["reference_confirmation_required"] and not r["automatic_simulation_approved"] for r in result["results"])
    assert result["model_target_conventions"]["requested_conventions_do_not_certify_model_targets"]
    assert result["model_target_conventions"]["status"] == "unreconciled_training_source_labels"
    assert not result["model_target_conventions"]["physical_normalized_chord_Alpha_Re_and_quarter_chord_Cm_qualified"]
    assert all(r.get("training_label_conventions_reconciled") is False for r in result["results"] if r["status"] == "surrogate_estimate")


def test_all_exact_references_avoid_model_loading(payload, reference):
    payload["geometries"], payload["requests"] = payload["geometries"][:1], payload["requests"][:1]

    def forbidden():
        pytest.fail("Model was loaded despite a matching reference")

    result = screen.screen_batch(payload, references=reference, model_loader=forbidden)
    assert result["models_loaded"] == 0 and result["reference_cache_hits"] == 1
    assert result["queries"]["q5"]["small_pool_not_comparable_to_development_benchmark"]


@pytest.mark.parametrize("field,value", [("Alpha", 5.000000001), ("Re", 200000.000001), ("Ncrit", 9.000001)])
def test_no_rounded_condition_reference_matches(payload, reference, field, value):
    for request in payload["requests"]:
        request[field] = value
    result = screen.screen_batch(payload, references=reference, model_loader=loader)
    assert result["reference_cache_hits"] == 0 and result["surrogate_estimates"] == 20


def test_geometry_hash_not_name_controls_reference_reuse(payload, reference):
    identical = deepcopy(payload)
    payload["geometries"][0]["geometry"]["upper"][2][1] += .01
    changed = screen.screen_batch(payload, references=reference, model_loader=loader)
    assert changed["reference_cache_hits"] == 0
    identical["geometries"][0]["geometry_id"] = "renamed"
    identical["requests"][0]["geometry_id"] = "renamed"
    assert screen.screen_batch(identical, references=reference)["reference_cache_hits"] == 1


def test_invalid_geometry_is_visible_without_clipping_or_rank(payload):
    payload["geometries"][0]["geometry"]["lower"] = deepcopy(payload["geometries"][0]["geometry"]["upper"])
    result = screen.screen_batch(payload, model_loader=loader)
    bad = result["results"][0]
    assert result["n_requests"] == 20 and result["surrogate_estimates"] == 19
    assert bad["status"] == "geometry_referral" and bad["rank"] is None and bad["signed_LD"] is None and bad["deferred"]
    assert result["queries"]["q5"]["unresolved_request_ids"] == ["r00"]


def test_integer_coordinate_overflow_refers_only_the_affected_geometry(payload):
    payload["geometries"][0]["geometry"]["upper"][2][1] = 10**400
    result = screen.screen_batch(payload, model_loader=loader)
    assert result["n_requests"] == 20 and result["surrogate_estimates"] == 19
    assert result["results"][0]["status"] == "geometry_referral" and result["results"][0]["rank"] is None


@pytest.mark.parametrize("field", ["xtr_upper", "xtr_lower", "roughness", "transition_model"])
def test_unsupported_physics_settings_are_visible_and_cannot_reuse_free_transition_cache(payload, reference, field):
    payload["requests"][0][field] = .05
    result = screen.screen_batch(payload, references=reference, model_loader=loader)
    assert result["reference_cache_hits"] == 0 and result["surrogate_estimates"] == 19
    assert result["results"][0]["status"] == "physics_referral" and result["results"][0]["unsupported_fields"] == [field]
    assert result["results"][0]["rank"] is None and result["results"][0]["deferred"]
    reference["records"][0][field] = .05
    with pytest.raises(ValueError, match="Unsupported reference-cache fields"):
        screen.screen_batch(payload, references=reference)


def test_one_saturated_member_refers_that_point_and_keeps_other_candidates(payload):
    class Saturated(SavedModel):
        def predict(self, features):
            output = super().predict(features)
            output[0, 1] = 8.
            return output

    result = screen.screen_batch(payload, model_loader=lambda: ([SavedModel(), Saturated(), SavedModel()], {}))
    assert result["surrogate_estimates"] == 19
    assert result["results"][0]["status"] == "numerical_referral"
    assert result["results"][0]["Cd"] is None and result["results"][0]["deferred"]
    assert not result["qualified_confidence"] and not result["automatic_simulation_approved"]


def test_failed_inference_never_removes_requests(payload):
    class Failed(SavedModel):
        def predict(self, features):
            raise ValueError("float32 numerical range")

    result = screen.screen_batch(payload, model_loader=lambda: ([Failed()] * 3, {}))
    assert len(result["results"]) == 20 and result["surrogate_estimates"] == 0
    assert all(r["status"] == "numerical_referral" and r["rank"] is None for r in result["results"])


def test_row_specific_predictor_exception_does_not_poison_healthy_queries(payload):
    payload["requests"].append({**payload["requests"][0], "request_id": "overflow", "query_id": "q_overflow", "Alpha": 1e100})

    class Float32Guard(SavedModel):
        def predict(self, features):
            if (features.Alpha.abs() > np.finfo(np.float32).max).any():
                raise ValueError("A row is not float32-representable")
            return super().predict(features)

    result = screen.screen_batch(payload, model_loader=lambda: ([Float32Guard()] * 3, {}))
    assert result["surrogate_estimates"] == 20 and result["inference_partition_batches"] > 1
    assert all(r["status"] == "surrogate_estimate" for r in result["results"][:20])
    assert result["results"][-1]["status"] == "numerical_referral" and result["results"][-1]["deferred"]


def test_unrepresentable_ensemble_spread_is_a_row_referral(payload):
    class WideDisagreement(SavedModel):
        def __init__(self, sign):
            self.sign = sign

        def predict(self, features):
            output = super().predict(features)
            output[0, 0] = self.sign * 1.7e308
            return output

    result = screen.screen_batch(payload, model_loader=lambda: ([WideDisagreement(1), WideDisagreement(-1), WideDisagreement(-1)], {}))
    assert result["surrogate_estimates"] == 19 and result["results"][0]["status"] == "numerical_referral"
    assert "decoding failed" in result["results"][0]["referral_reason"]
    assert all(r["status"] == "surrogate_estimate" for r in result["results"][1:])


def test_exact_input_keys_do_not_collapse_large_integer_coordinate_values(payload, tmp_path):
    geometry = deepcopy(payload["geometries"][0])
    geometry["geometry"]["upper"][2][1] = 2**53
    first_features, first = screen.prepare_geometry(geometry, tmp_path)
    geometry["geometry"]["upper"][2][1] += 1
    second_features, second = screen.prepare_geometry(geometry, tmp_path)
    assert first_features == second_features
    assert first["geometry_sha256"] != second["geometry_sha256"]
    assert not first["geometry_qualified"] and not second["geometry_qualified"]


def test_signed_negative_lift_ties_and_truth_poison_do_not_drop_candidates(payload):
    class Negative(SavedModel):
        def predict(self, features):
            result = super().predict(features)
            result[:, 0] = -1.
            return result

    for request in payload["requests"]:
        request["actual_Cl"], request["prior_error"] = 1e10, -1e10
    result = screen.screen_batch(payload, model_loader=lambda: ([Negative()] * 3, {}))
    assert all(r["signed_LD"] < 0 for r in result["results"])
    assert result["queries"]["q5"]["shortlist_ids"] == [f"g{i:02d}" for i in range(5)]
    assert len(result["queries"]["q5"]["exact_score_ties"]) == 20
    assert not any("actual_Cl" in row or "prior_error" in row for row in result["results"])


def test_reference_only_missing_cases_and_unsupported_physics_remain_unresolved(payload, reference):
    first = screen.screen_batch(payload, references=reference)
    assert first["reference_cache_hits"] == 1 and first["models_loaded"] == 0
    assert first["results"][1]["status"] == "reference_needed"
    for row in payload["requests"]:
        row["Mach"] = .1
    reference["records"][0]["Mach"] = .1
    result = screen.screen_batch(payload, references=reference, model_loader=lambda: pytest.fail("Compressible inference attempted"))
    assert result["reference_cache_hits"] == 1 and result["models_loaded"] == 0
    assert all(r["status"] == "physics_referral" for r in result["results"][1:])


def test_unmatched_conventions_do_not_infer_or_reuse_reference(payload, reference):
    payload["conventions"]["moment_reference"] = "mid_chord"
    result = screen.screen_batch(payload, references=reference, model_loader=lambda: pytest.fail("Unsupported conventions inferred"))
    assert result["reference_cache_hits"] == 0 and all(r["status"] == "physics_referral" for r in result["results"])


@pytest.mark.parametrize("change", ["duplicate", "nonfinite", "zero_drag", "missing_provenance", "missing_convention"])
def test_invalid_or_ambiguous_reference_cache_rejected(payload, reference, change):
    record = reference["records"][0]
    if change == "duplicate":
        reference["records"].append(deepcopy(record))
    elif change == "nonfinite":
        record["Cm"] = float("nan")
    elif change == "zero_drag":
        record["Cd"] = 0.
    elif change == "missing_provenance":
        del record["source_url"]
    else:
        del record["conventions"]["flow"]
    with pytest.raises(ValueError):
        screen.screen_batch(payload, references=reference)


@pytest.mark.parametrize("change", ["missing_mach", "duplicate_id", "query_mismatch", "missing_geometry", "missing_convention", "boolean_re"])
def test_request_schema_and_query_pool_checks(payload, change):
    if change == "missing_mach":
        del payload["requests"][0]["Mach"]
    elif change == "duplicate_id":
        payload["requests"][1]["request_id"] = payload["requests"][0]["request_id"]
    elif change == "query_mismatch":
        payload["requests"][1]["Alpha"] = 6.
    elif change == "missing_geometry":
        payload["requests"][0]["geometry_id"] = "missing"
    elif change == "missing_convention":
        del payload["conventions"]["transition"]
    else:
        payload["requests"][0]["Re"] = True
    with pytest.raises(ValueError):
        screen.screen_batch(payload)


def test_geometry_file_cannot_escape_input_directory(payload, tmp_path):
    payload["geometries"][0]["geometry"] = {"format": "selig", "path": "../outside.dat"}
    result = screen.screen_batch(payload, base=tmp_path)
    assert result["results"][0]["status"] == "geometry_referral"
    assert "within the request directory" in result["results"][0]["geometry_error"]


def test_lednicer_distinct_native_endpoints_are_not_closed(payload, tmp_path):
    (tmp_path / "native.dat").write_text("native\n3 3\n0 .00536\n.5 .1\n1 0\n0 0\n.5 -.1\n1 0\n")
    payload["geometries"][0]["geometry"] = {"format": "lednicer", "path": "native.dat"}
    result = screen.screen_batch(payload, base=tmp_path, model_loader=loader)
    assert result["results"][0]["status"] == "geometry_referral"
    assert "endpoint gap" in result["results"][0]["geometry_error"]


def test_model_bundle_roundtrip_and_external_receipt_anchor(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    models, hashes, trials = [], {}, {}
    for seed in screen.SEEDS:
        model = SavedModel()
        model.random_state, model.input_scaling, model.auxiliary_weight = seed, "profile_rms_floor_1pct", .1
        model.symmetry_, model.feature_names_in_, model.target_names, model.training_metadata_ = True, screen.RAW_FEATURE_NAMES, screen.TARGETS, {}
        path = run / f"seed-{seed}.joblib"
        joblib.dump(model, path)
        hashes[path.name] = screen._hash(path.read_bytes())
        trials[f"fold_0_seed_{seed}_cdp_profile_scaling"] = {"model_path": path.name,
            "status": "success", "evaluation_status": "success", "result": {"training_metadata": {}}}
    manifest = {"status": "completed", "phase": "completed", "production_promotion": False,
        "study_variant": "selective_profile_floor_1pct", "canonical_validation_test_used_for_model_apis": False,
        "target_names": list(screen.TARGETS), "target_transforms": {"Cl": "identity", "Cd": "log", "Cm": "identity"},
        "feature_columns": list(screen.RAW_FEATURE_NAMES), "plan": {"seeds": list(screen.SEEDS)},
        "trials": trials}
    manifest_path = run / "fold_study.json"
    manifest_path.write_text(json.dumps(manifest))
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"status": "verified", "verified_member_models": 18,
        "manifest_sha256": screen._hash(manifest_path.read_bytes()), "model_sha256": hashes}))
    anchor = screen._hash(receipt.read_bytes())
    monkeypatch.setattr(screen, "TorchMLPRegressor", SavedModel)
    models, evidence = screen.load_ensemble(run, receipt, anchor, 0)
    assert len(models) == 3 and evidence["fold"] == 0 and evidence["experimental_unpromoted"]
    monkeypatch.setattr(screen.joblib, "load", lambda p: pytest.fail("Untrusted model executed"))
    manifest["target_transforms"]["Cd"] = "identity"
    manifest_path.write_text(json.dumps(manifest))
    changed = json.loads(receipt.read_text())
    changed["manifest_sha256"] = screen._hash(manifest_path.read_bytes())
    receipt.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="research bundle"):
        screen.load_ensemble(run, receipt, screen._hash(receipt.read_bytes()), 0)
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="trusted SHA256"):
        screen.load_ensemble(run, receipt, anchor, 0)


def test_file_roundtrip_preserves_all_cases_and_outputs_hashes(payload, reference, tmp_path):
    requests, refs, output = tmp_path / "requests.json", tmp_path / "references.json", tmp_path / "output"
    requests.write_text(json.dumps(payload))
    refs.write_text(json.dumps(reference))
    report = screen.run_screening(requests, output, references=refs)
    assert report["n_requests"] == 20 and report["models_loaded"] == 0 and report["model_fits"] == report["solver_runs"] == 0
    assert set(p.name for p in output.iterdir()) == {"screening.json", "candidates.csv", "shortlist.csv",
                                                   "initial_review.csv", "deferred_review.csv", "artifact_hashes.json"}
    for name, digest in json.loads((output / "artifact_hashes.json").read_text()).items():
        assert screen._hash((output / name).read_bytes()) == digest
    assert len(json.loads((output / "screening.json").read_text())["results"]) == 20
    with pytest.raises(ValueError, match="fresh"):
        screen.run_screening(requests, output)
    with pytest.raises(ValueError, match="every model option"):
        screen.run_screening(requests, tmp_path / "bad", fold=0)
