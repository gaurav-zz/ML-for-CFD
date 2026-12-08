"""Fit-free synthetic live-screening tests; computational execution belongs on cloud."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.training import screening_benchmark as bench


class SavedModel:
    """Synthetic saved predictor, not a fitted aerodynamic model."""

    def predict(self, features):
        return np.column_stack((features.max_thickness + .7,
                                np.full(len(features), -4.), np.full(len(features), -.02)))


@pytest.fixture
def example():
    rows, geometry, identities = [], [], {}
    for fold in range(3):
        ids = [f"{fold}-{i:02d}" for i in range(24)]
        identities[str(fold)] = {"audit": {"geometry_ids": ids}}
        for i, geometry_id in enumerate(ids):
            profile = {name: 0. for name in bench.RAW_FEATURE_NAMES if name not in
                       ("Alpha", "alpha_sin", "alpha_cos", "log10_re", "Ncrit")}
            geometry.append({"geometry_id": geometry_id, **profile, "max_thickness": .1 + i / 1000})
            for alpha in bench.demo.ALPHAS:
                rows.append({"geometry_id": geometry_id, "Alpha": float(alpha), "Re": 200000., "Ncrit": 9.,
                    "fold_id": fold, "canonical_train_position": len(rows), "partition": "audit"})
    rows, geometry = pd.DataFrame(rows), pd.DataFrame(geometry)
    features, names = bench.assemble_features(rows[bench.demo.ra.KEYS], geometry)
    prediction, spread = bench.predict_ensemble([SavedModel()] * 3, features[names])
    rows[bench.demo.PREDICTED] = prediction
    rows["predicted_score"] = prediction[:, 0] / prediction[:, 1]
    rows["raw_log_Cd_std"] = spread
    rows[bench.demo.ACTUAL] = prediction
    return rows, geometry, identities


def test_signed_ranking_ties_truth_poison_and_deferred_candidates(example):
    rows = example[0].loc[lambda x: x.fold_id.eq(0) & x.Alpha.eq(5)].copy()
    predicted = rows[bench.demo.PREDICTED].to_numpy(copy=True)
    predicted[:, 0] = -1.
    before = bench.rank_candidates(rows, predicted, np.zeros(len(rows)))
    rows[bench.demo.ACTUAL], rows["risk_budget_0.2"] = np.nan, np.inf
    after = bench.rank_candidates(rows, predicted, np.zeros(len(rows)))
    pd.testing.assert_frame_equal(before, after)
    assert before.geometry_id.tolist() == sorted(rows.geometry_id)
    assert before.predicted_score.lt(0).all()
    assert before.selected_S5.sum() == 5 and before.selected_S10.sum() == 10
    assert before.deferred_review_S10.sum() == 14
    assert before.mandatory_reference_review.all() and not before.cfd_approved.any()
    assert not any(c.startswith(("actual_", "risk_")) for c in before)


def test_unsupported_pool_keeps_every_candidate(example):
    rows = example[0].iloc[:3]
    ranked = bench.rank_candidates(rows, rows[bench.demo.PREDICTED].to_numpy(), np.zeros(len(rows)))
    assert len(ranked) == 3 and not ranked.selected_S10.any() and ranked.deferred_review_S10.all()


@pytest.mark.parametrize("value", [np.nan, np.inf, -20., 8.])
def test_invalid_or_saturated_raw_members_are_not_clipped(example, value):
    class BadModel(SavedModel):
        def predict(self, features):
            result = super().predict(features)
            result[0, 1] = value
            return result

    with pytest.raises(ValueError):
        frame, names = bench.assemble_features(example[0][bench.demo.ra.KEYS], example[1])
        bench.predict_ensemble([SavedModel(), BadModel(), SavedModel()], frame[names])


@pytest.mark.parametrize("column,value", [("Cd", 0.), ("Cd", -1.), ("Cl", np.inf), ("Cm", np.nan)])
def test_invalid_physical_predictions_abort(example, column, value):
    rows = example[0].iloc[:3]
    predicted = rows[bench.demo.PREDICTED].to_numpy(copy=True)
    predicted[0, bench.demo.ra.TARGETS.index(column)] = value
    with pytest.raises(ValueError):
        bench.rank_candidates(rows, predicted, np.zeros(len(rows)))


def test_batch_pointwise_equivalence_and_timing_scope(example, monkeypatch):
    rows, geometry, _ = example
    requests = rows.loc[rows.fold_id.eq(0) & rows.Alpha.eq(5), bench.demo.IDENTITY]
    monkeypatch.setattr(bench, "BATCH_REPEATS", 2)
    monkeypatch.setattr(bench, "POINT_REPEATS", 2)
    candidates, timing = bench.benchmark_cell([SavedModel()] * 3, requests, geometry, list(bench.RAW_FEATURE_NAMES))
    assert len(candidates) == timing["n_requests"] == 24
    assert timing["max_point_batch_absolute_difference"] == 0
    for name in ("warm_batch_inference", "warm_pointwise_inference", "warm_screening_including_assembly_and_ranking"):
        assert len(timing[name]["samples_seconds"]) == 2
        assert timing[name]["minimum_seconds"] <= timing[name]["median_seconds"] <= timing[name]["maximum_seconds"]
    assert timing["batch_predictions_per_second"] > 0


def test_lookup_requires_exact_conditions_and_positions(example):
    rows = example[0]
    indexed = rows.set_index(bench.demo.JOIN)[bench.demo.ACTUAL]
    found = bench._lookup(indexed, rows.iloc[:5])
    assert len(found) == 5
    changed = rows.iloc[:5].copy()
    changed.loc[changed.index[0], "Alpha"] += 1e-9
    with pytest.raises(ValueError, match="exact"):
        bench._lookup(indexed, changed)


@pytest.fixture
def benchmark_inputs(tmp_path, monkeypatch, example):
    rows, geometry, identities = example
    source, run = tmp_path / "conditional", tmp_path / "selective"
    source.mkdir()
    run.mkdir()
    rows.to_csv(source / "audit_rows.csv", index=False)
    cloud = tmp_path / "cloud-validation.json"
    cloud.write_text("{}")
    geometry_path = tmp_path / "geometry.csv"
    geometry.to_csv(geometry_path, index=False)
    trials, hashes = {}, {}
    for fold in range(3):
        for seed in bench.SEEDS:
            model = SavedModel()
            model.random_state, model.input_scaling, model.auxiliary_weight = seed, "profile_rms_floor_1pct", .1
            model.symmetry_, model.feature_names_in_, model.training_metadata_ = True, bench.RAW_FEATURE_NAMES, {}
            path = run / f"model-{fold}-{seed}.joblib"
            joblib.dump(model, path)
            hashes[path.name] = bench.demo.ra._digest(path)
            trials[f"fold_{fold}_seed_{seed}_cdp_profile_scaling"] = {"model_path": path.name,
                "status": "success", "evaluation_status": "success", "result": {"training_metadata": {}}}
    manifest = {"status": "completed", "phase": "completed", "production_promotion": False,
        "study_variant": "selective_profile_floor_1pct", "canonical_validation_test_used_for_model_apis": False,
        "target_names": bench.demo.ra.TARGETS, "feature_columns": list(bench.RAW_FEATURE_NAMES), "trials": trials,
        "run_metadata": {"dataset": {"geometry_sha256": bench.demo.ra._digest(geometry_path)}},
        "plan": {"seeds": list(bench.SEEDS), "fold_plan": {"folds": {str(f): {"partitions": {
            "evaluation": {"geometry_ids": identities[str(f)]["audit"]["geometry_ids"]}}} for f in range(3)}}}}
    bench.demo.rc._json(run / "fold_study.json", manifest)
    receipt = {"status": "verified", "verified_member_models": 18, "source_sha256": bench.demo.SOURCE_SHA256,
        "manifest_sha256": bench.demo.ra._digest(run / "fold_study.json"), "model_sha256": hashes}
    receipt_path = tmp_path / "models.json"
    bench.demo.rc._json(receipt_path, receipt)
    trace = {"file_sha256": bench.demo._fingerprints(source), "cloud_receipt": str(cloud),
        "cloud_receipt_sha256": bench.demo.ra._digest(cloud), "source": {"manifest_sha256": receipt["manifest_sha256"]}}
    monkeypatch.setattr(bench.demo, "_load_predictions", lambda p: (rows.copy(), identities, trace))
    monkeypatch.setattr(bench, "TorchMLPRegressor", SavedModel)
    monkeypatch.setattr(bench, "BATCH_REPEATS", 1)
    monkeypatch.setattr(bench, "POINT_REPEATS", 1)
    return dict(conditional_run=source, selective_run=run, geometry=geometry_path,
                model_receipt=receipt_path, model_receipt_sha256=bench.demo.ra._digest(receipt_path),
                output_dir=tmp_path / "benchmark")


def test_roundtrip_freeze_precedes_reference_and_hashes_remain_valid(benchmark_inputs, monkeypatch):
    args = benchmark_inputs
    output = args["output_dir"]
    original = bench.demo._read_csv
    reads = []

    def checked_read(path, columns):
        assert columns == bench.demo.JOIN + bench.demo.ACTUAL
        assert (output / "freeze_receipt.json").is_file()
        assert all(not c.startswith("actual_") for c in pd.read_csv(output / "candidates.csv").columns)
        reads.append(path)
        return original(path, columns)

    monkeypatch.setattr(bench.demo, "_read_csv", checked_read)
    report = bench.run_benchmark(**args)
    assert len(reads) == 1 and report["models_loaded"] == 9
    assert report["n_cells"] == 9 and report["n_evaluations"] == 18 and report["matched_query_rows"] == 216
    assert report["model_fits"] == report["solver_runs"] == 0
    assert not report["qualified_confidence"] and not report["holdouts_scored"]
    assert report["live_ranking_matches_cached_demo"]
    plan = json.loads((output / "plan.json").read_text())
    assert not plan["cached_risk_scores_used"] and not plan["cached_predictions_used_for_selection"]
    assert all(set(v) == {"S5", "S10"} for v in plan["shortlists"].values())
    for name, digest in json.loads((output / "artifact_hashes.json").read_text()).items():
        assert bench.demo.ra._digest(output / name) == digest
    for name, digest in report["pre_reference_sha256"].items():
        assert bench.demo.ra._digest(output / name) == digest
    assert all(t["equal_cost_reference_break_even_seconds_per_candidate"] > 0 for t in report["timings"])


@pytest.mark.parametrize("change", ["model_hash", "manifest_hash", "geometry_hash", "feature_order", "model_path"])
def test_invalid_artifacts_fail_before_model_load_or_output(benchmark_inputs, monkeypatch, change):
    args = benchmark_inputs
    receipt = json.loads(args["model_receipt"].read_text())
    manifest_path = args["selective_run"] / "fold_study.json"
    if change == "model_hash":
        (args["selective_run"] / "model-0-42.joblib").write_bytes(b"corrupt model bytes")
    elif change == "manifest_hash":
        manifest_path.write_text("{}")
    elif change == "geometry_hash":
        args["geometry"].write_text("changed")
    else:
        manifest = json.loads(manifest_path.read_text())
        if change == "feature_order":
            manifest["feature_columns"].reverse()
        else:
            manifest["trials"]["fold_0_seed_42_cdp_profile_scaling"]["model_path"] = "../../untrusted.joblib"
        manifest_path.write_text(json.dumps(manifest))
        receipt["manifest_sha256"] = bench.demo.ra._digest(manifest_path)
        args["model_receipt"].write_text(json.dumps(receipt))
        args["model_receipt_sha256"] = bench.demo.ra._digest(args["model_receipt"])
        rows, identities, trace = bench.demo._load_predictions(args["conditional_run"])
        trace["source"]["manifest_sha256"] = receipt["manifest_sha256"]
        monkeypatch.setattr(bench.demo, "_load_predictions", lambda p: (rows, identities, trace))
    monkeypatch.setattr(bench.joblib, "load", lambda p: pytest.fail("Unsafe model deserialization"))
    with pytest.raises(ValueError):
        bench.run_benchmark(**args)
    assert not args["output_dir"].exists()


def test_changed_reference_cannot_publish_completion(benchmark_inputs, monkeypatch):
    original = bench.demo._read_csv

    def mutate(path, columns):
        frame = original(path, columns)
        with path.open("a") as stream:
            stream.write("\n")
        return frame

    monkeypatch.setattr(bench.demo, "_read_csv", mutate)
    with pytest.raises(ValueError, match="changed"):
        bench.run_benchmark(**benchmark_inputs)
    assert (benchmark_inputs["output_dir"] / "freeze_receipt.json").exists()
    assert not (benchmark_inputs["output_dir"] / "summary.json").exists()


def test_fresh_output_guard_precedes_input_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.demo, "_load_predictions", lambda p: pytest.fail("Inputs loaded before guard"))
    with pytest.raises(ValueError, match="fresh"):
        bench.run_benchmark(tmp_path / "source", tmp_path / "run", tmp_path / "geometry", tmp_path / "models", tmp_path, "trusted")


@pytest.mark.parametrize("changed_input", ["geometry", "model_receipt"])
def test_inputs_changed_between_loading_and_freeze_cannot_publish(benchmark_inputs, monkeypatch, changed_input):
    original = bench.benchmark_cell
    mutated = False

    def mutate(*args):
        nonlocal mutated
        result = original(*args)
        if not mutated:
            with benchmark_inputs[changed_input].open("a") as stream:
                stream.write("\n")
            mutated = True
        return result

    monkeypatch.setattr(bench, "benchmark_cell", mutate)
    with pytest.raises(ValueError, match="changed"):
        bench.run_benchmark(**benchmark_inputs)
    assert not (benchmark_inputs["output_dir"] / "summary.json").exists()


def test_forged_receipt_cannot_reanchor_model_trust(benchmark_inputs, monkeypatch):
    args = benchmark_inputs
    model_path = args["selective_run"] / "model-0-42.joblib"
    model_path.write_bytes(b"untrusted executable serialization")
    receipt = json.loads(args["model_receipt"].read_text())
    receipt["model_sha256"][model_path.name] = bench.demo.ra._digest(model_path)
    args["model_receipt"].write_text(json.dumps(receipt))
    monkeypatch.setattr(bench.joblib, "load", lambda p: pytest.fail("Forged model executed"))
    with pytest.raises(ValueError, match="independently trusted"):
        bench.run_benchmark(**args)
    assert not args["output_dir"].exists()


def test_receipt_swap_cannot_change_authorized_model_bytes(benchmark_inputs, monkeypatch):
    args = benchmark_inputs
    original = bench.Path.read_bytes
    swapped = False

    def swap(path):
        nonlocal swapped
        contents = original(path)
        if path == args["model_receipt"] and not swapped:
            swapped = True
            model_path = args["selective_run"] / "model-0-42.joblib"
            model_path.write_bytes(b"untrusted replacement")
            forged = json.loads(contents)
            forged["model_sha256"][model_path.name] = bench.demo.ra._digest(model_path)
            path.write_text(json.dumps(forged))
        return contents

    monkeypatch.setattr(bench.Path, "read_bytes", swap)
    monkeypatch.setattr(bench.joblib, "load", lambda p: pytest.fail("Receipt swap permitted executable input"))
    with pytest.raises(ValueError, match="model digest"):
        bench.run_benchmark(**args)
    assert not args["output_dir"].exists()
