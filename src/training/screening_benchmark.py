"""Fit-free live score-only screening benchmark on the fixed development queries."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

from src.data.features import assemble_features
from src.models.ensemble import SEEDS, aggregate_predictions
from src.models.torch_mlp import RAW_FEATURE_NAMES, TorchMLPRegressor
from src.training import screening_shortlist as demo
from src.training.targets import INVERSE_LIMITS

BATCH_REPEATS, POINT_REPEATS = 5, 3
RTOL, ATOL = 5e-5, 2e-5


def predict_ensemble(models, features):
    """Decode only unsaturated raw predictions; never hide clipping in rankings."""
    demo.ra._require(len(models) == 3 and len(features) > 0, "Three members and nonempty features required")
    raw = np.stack([model.predict(features) for model in models]).astype(float)
    demo.ra._finite(raw, (3, len(features), 3), "Raw member predictions")
    low, high = np.log(INVERSE_LIMITS)
    demo.ra._require(((raw[:, :, 1] >= low) & (raw[:, :, 1] <= high)).all(),
                     "Saturated member: abort screening rather than clip or drop rows")
    physical = raw.copy()
    physical[:, :, 1] = np.exp(raw[:, :, 1])
    result = aggregate_predictions(physical)
    return result["prediction"], raw[:, :, 1].std(axis=0, ddof=1)


def rank_candidates(requests, prediction, spread):
    """Pure input/prediction-only signed L/D ranking, with explicit deferred reviews."""
    demo._identities(requests)
    prediction = demo.ra._finite(prediction, (len(requests), 3), "Live physical predictions")
    spread = demo.ra._finite(spread, (len(requests),), "Raw log-Cd spread")
    demo.ra._require((prediction[:, 1] > 0).all() and (spread >= 0).all(), "Invalid Cd/spread")
    rows = requests[demo.IDENTITY].copy()
    rows[demo.PREDICTED] = prediction
    rows["raw_log_Cd_std"] = spread
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        rows["predicted_score"] = prediction[:, 0] / prediction[:, 1]
    demo.ra._finite(rows.predicted_score.to_numpy(), (len(rows),), "Signed L/D")
    rows = rows.sort_values(["predicted_score", "geometry_id"], ascending=[False, True]).reset_index(drop=True)
    rows["predicted_rank"] = np.arange(1, len(rows) + 1)
    rows["status"] = "supported" if len(rows) >= demo.M else "unsupported_minimum_pool"
    for method, budget in (("S5", demo.K), ("S10", demo.B)):
        rows[f"selected_{method}"] = rows.predicted_rank.le(budget) & rows.status.eq("supported")
        rows[f"deferred_review_{method}"] = ~rows[f"selected_{method}"]
    rows["mandatory_reference_review"], rows["cfd_approved"] = True, False
    return rows


def _timing(samples):
    values = demo.ra._finite(np.asarray(samples), (len(samples),), "Timing samples")
    demo.ra._require(len(values) > 0 and (values > 0).all(), "Positive timing samples required")
    return {"samples_seconds": values.tolist(), "median_seconds": float(np.median(values)),
            "minimum_seconds": float(values.min()), "maximum_seconds": float(values.max())}


def benchmark_cell(models, requests, geometry, names):
    """Time assembly, first call, warm batched screening, and equivalent point calls."""
    start = perf_counter()
    assembled, columns = assemble_features(requests[demo.ra.KEYS], geometry)
    demo.ra._require(columns == names, "Feature order does not match saved models")
    features = assembled[names]
    assembly_seconds = perf_counter() - start
    start = perf_counter()
    prediction, spread = predict_ensemble(models, features)
    first_inference_seconds = perf_counter() - start
    candidates = rank_candidates(requests, prediction, spread)
    inference, screening, pointwise = [], [], []
    for _ in range(BATCH_REPEATS):
        start = perf_counter()
        frame, columns = assemble_features(requests[demo.ra.KEYS], geometry)
        prepared = frame[columns]
        infer_start = perf_counter()
        warm, raw_spread = predict_ensemble(models, prepared)
        infer_end = perf_counter()
        ranked = rank_candidates(requests, warm, raw_spread)
        ended = perf_counter()
        np.testing.assert_allclose(warm, prediction, rtol=RTOL, atol=ATOL)
        demo.ra._require(ranked.geometry_id.tolist() == candidates.geometry_id.tolist(), "Unstable warm ranking")
        inference.append(infer_end - infer_start)
        screening.append(ended - start)
    maximum_difference = 0.
    single_requests = [features.iloc[[i]] for i in range(len(features))]
    for _ in range(POINT_REPEATS):
        start = perf_counter()
        singles = np.concatenate([predict_ensemble(models, request)[0] for request in single_requests])
        pointwise.append(perf_counter() - start)
        np.testing.assert_allclose(singles, prediction, rtol=RTOL, atol=ATOL)
        maximum_difference = max(maximum_difference, float(np.abs(singles - prediction).max()))
        single_rank = rank_candidates(requests, singles, spread)
        demo.ra._require(single_rank.geometry_id.tolist() == candidates.geometry_id.tolist(),
                         "Point/batch rank disagreement: report not qualified for benchmark comparison")
    batch, points, workflow = _timing(inference), _timing(pointwise), _timing(screening)
    return candidates, {"n_requests": len(requests), "feature_assembly_seconds": assembly_seconds,
        "first_call_for_query_inference_seconds": first_inference_seconds, "warm_batch_inference": batch,
        "warm_screening_including_assembly_and_ranking": workflow, "warm_pointwise_inference": points,
        "batch_predictions_per_second": len(requests) / batch["median_seconds"],
        "pointwise_over_batch_time_ratio": points["median_seconds"] / batch["median_seconds"],
        "max_point_batch_absolute_difference": maximum_difference}


def _lookup(reference, requests):
    keys = pd.MultiIndex.from_frame(requests[demo.JOIN])
    found = reference.reindex(keys)
    demo.ra._require(found.notna().all().all(), "Missing exact cached reference; no interpolation")
    return found.reset_index()


def run_benchmark(conditional_run, selective_run, geometry, model_receipt, output_dir, model_receipt_sha256):
    source, run, geometry_path, receipt_path = map(Path, (conditional_run, selective_run, geometry, model_receipt))
    output = Path(output_dir)
    demo.ra._require(not output.exists() and not output.is_symlink() and
        not any(output.resolve().is_relative_to(p.resolve()) for p in (source, run)), "Output must be fresh and outside inputs")
    started = perf_counter()
    cached, identities, trace = demo._load_predictions(source)
    receipt_contents = receipt_path.read_bytes()
    demo.ra._require(hashlib.sha256(receipt_contents).hexdigest() == model_receipt_sha256,
                     "Model receipt must match its independently trusted SHA256 before deserialization")
    receipt = json.loads(receipt_contents)
    manifest_path = run / "fold_study.json"
    demo.ra._require(receipt["status"] == "verified" and receipt["verified_member_models"] == 18 and
        receipt["source_sha256"] == demo.SOURCE_SHA256 and
        demo.ra._digest(manifest_path) == trace["source"]["manifest_sha256"] == receipt["manifest_sha256"],
        "Verified selective-model manifest mismatch")
    manifest = json.loads(manifest_path.read_text())
    demo.ra._require(manifest["status"] == manifest["phase"] == "completed" and
        manifest["study_variant"] == "selective_profile_floor_1pct" and not manifest["production_promotion"] and
        not manifest["canonical_validation_test_used_for_model_apis"] and manifest["target_names"] == demo.ra.TARGETS and
        manifest["plan"]["seeds"] == list(SEEDS), "Fixed development model contract mismatch")
    geometry_hash = demo.ra._digest(geometry_path)
    demo.ra._require(geometry_hash == manifest["run_metadata"]["dataset"]["geometry_sha256"],
                     "Processed geometry hash mismatch")
    names = manifest["feature_columns"]
    demo.ra._require(names == list(RAW_FEATURE_NAMES), "Unexpected feature schema")
    geometry_table = pd.read_csv(geometry_path, dtype={"geometry_id": str}, keep_default_na=False)
    input_seconds = perf_counter() - started
    ledgers, cells, timing_rows, model_hashes, loading_warnings = [], [], [], {}, set()
    model_load_seconds = {}
    for fold in range(3):
        evaluation_ids = set(manifest["plan"]["fold_plan"]["folds"][str(fold)]["partitions"]["evaluation"]["geometry_ids"])
        demo.ra._require(set(identities[str(fold)]["audit"]["geometry_ids"]).issubset(evaluation_ids),
                         "Requests must remain outside model fit/stopping geometries")
        models = []
        start = perf_counter()
        for seed in SEEDS:
            trial = manifest["trials"][f"fold_{fold}_seed_{seed}_cdp_profile_scaling"]
            name = trial["model_path"]
            path = (run / name).resolve()
            demo.ra._require(path.is_relative_to(run.resolve()) and not (run / name).is_symlink() and
                trial["status"] == trial["evaluation_status"] == "success", "Trusted model path/status mismatch")
            contents = path.read_bytes()
            demo.ra._require(receipt["model_sha256"].get(name) == hashlib.sha256(contents).hexdigest(),
                             "Trusted model digest mismatch")
            # joblib is executable serialization: only the previously verified model hashes are accepted.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = joblib.load(io.BytesIO(contents))
            loading_warnings.update(str(w.message) for w in caught)
            demo.ra._require(isinstance(model, TorchMLPRegressor) and model.random_state == seed and
                model.input_scaling == "profile_rms_floor_1pct" and model.auxiliary_weight == .1 and
                model.symmetry_ and list(model.feature_names_in_) == names and
                model.training_metadata_ == trial["result"]["training_metadata"], "Saved model/scaler metadata mismatch")
            model_hashes[name] = receipt["model_sha256"][name]
            models.append(model)
        model_load_seconds[str(fold)] = perf_counter() - start
        for alpha in demo.ALPHAS:
            rows = cached.loc[cached.fold_id.eq(fold) & cached.Alpha.eq(alpha) & cached.Re.eq(200000) & cached.Ncrit.eq(9)]
            requests = rows[demo.IDENTITY].sort_values("geometry_id").reset_index(drop=True)
            demo.ra._require(len(requests) >= demo.M, "Benchmark requires supported fixed query pools")
            candidates, timings = benchmark_cell(models, requests, geometry_table, names)
            cell_id = f"fold_{fold}_alpha_{alpha}"
            candidates["cell_id"] = cell_id
            expected = rows.sort_values(["predicted_score", "geometry_id"], ascending=[False, True])
            aligned = candidates.set_index("geometry_id").loc[rows.geometry_id, demo.PREDICTED].to_numpy()
            np.testing.assert_allclose(aligned, rows[demo.PREDICTED].to_numpy(), rtol=RTOL, atol=ATOL)
            demo.ra._require(candidates.geometry_id.tolist() == expected.geometry_id.tolist(),
                             "Live ranking differs from frozen cached demo")
            timing_rows.append({"cell_id": cell_id, "fold_id": fold, "Alpha": alpha, **timings})
            cells.append({"cell_id": cell_id, "fold_id": fold, "Alpha": alpha, "Re": 200000, "Ncrit": 9,
                "primary_query": alpha == 5, "status": "supported", "n_available": len(requests),
                "missing_geometry_ids": sorted(set(identities[str(fold)]["audit"]["geometry_ids"]) - set(requests.geometry_id)),
                "predicted_ties": demo._ties(candidates, "predicted_score", (demo.K, demo.B, demo.M))})
            ledgers.append(candidates)
    candidates = pd.concat(ledgers, ignore_index=True)
    shortlists = {cell["cell_id"]: {m: candidates.loc[candidates.cell_id.eq(cell["cell_id"]) &
        candidates[f"selected_{m}"], "geometry_id"].tolist() for m in ("S5", "S10")} for cell in cells}
    plan = {"status": "frozen_before_reference", "cells": cells, "shortlists": shortlists,
        "methods": ["S5", "S10"], "ranking": "signed Cl/Cd DESC, geometry_id ASC", "k": demo.K, "B": demo.B,
        "batch_repeats": BATCH_REPEATS, "point_repeats": POINT_REPEATS, "weights_sha256": model_hashes,
        "geometry_sha256": geometry_hash, "model_receipt_sha256": model_receipt_sha256,
        "source_trace": trace, "cached_risk_scores_used": False, "cached_predictions_used_for_selection": False}
    output.mkdir(parents=True, exist_ok=False)
    demo.rc._json(output / "plan.json", plan)
    demo.rc._json(output / "shortlists.json", shortlists)
    candidates.to_csv(output / "candidates.csv", index=False, mode="x")
    candidates.loc[candidates.deferred_review_S10].to_csv(output / "deferred_review.csv", index=False, mode="x")
    frozen = {p.name: demo.ra._digest(p) for p in output.iterdir()}
    demo.rc._json(output / "freeze_receipt.json", {"status": "frozen_before_reference", "artifact_sha256": frozen})
    frozen["freeze_receipt.json"] = demo.ra._digest(output / "freeze_receipt.json")
    # Selection is persisted before any actual coefficient columns are read.
    start = perf_counter()
    truth = demo._read_csv(source / "audit_rows.csv", demo.JOIN + demo.ACTUAL)
    demo._identities(truth)
    demo.ra._finite(truth[demo.ACTUAL].to_numpy(), (len(truth), 3), "Cached reference coefficients")
    demo.ra._require(truth.actual_Cd.gt(0).all(), "Invalid cached reference Cd")
    reference = truth.set_index(demo.JOIN)[demo.ACTUAL]
    reference_load_seconds = perf_counter() - start
    evaluations = []
    for cell, timings in zip(cells, timing_rows):
        pool = candidates.loc[candidates.cell_id.eq(cell["cell_id"])].copy()
        exhaustive, shortlist_lookup = [], []
        top10 = pool.loc[pool.selected_S10]
        for _ in range(BATCH_REPEATS):
            start = perf_counter()
            full_truth = _lookup(reference, pool)
            exhaustive.append(perf_counter() - start)
            start = perf_counter()
            _lookup(reference, top10)
            shortlist_lookup.append(perf_counter() - start)
        # Reuse the original evaluation definitions without claiming a live R10 result.
        lists = {cell["cell_id"]: {**shortlists[cell["cell_id"]], "R10": shortlists[cell["cell_id"]]["S10"]}}
        measured, _ = demo.evaluate(pool, [cell], lists, full_truth)
        evaluations.append(measured.loc[measured.method.isin(["S5", "S10"])])
        full, selected = _timing(exhaustive), _timing(shortlist_lookup)
        screen = timings["warm_screening_including_assembly_and_ranking"]["median_seconds"]
        timings.update(warm_exhaustive_cached_lookup=full, warm_top10_cached_lookup=selected,
            warm_screening_plus_top10_lookup_seconds=screen + selected["median_seconds"],
            exhaustive_lookup_over_screening_plus_lookup_ratio=full["median_seconds"] / (screen + selected["median_seconds"]),
            equal_cost_reference_break_even_seconds_per_candidate=screen / (len(pool) - demo.B))
    evaluation = pd.concat(evaluations, ignore_index=True)
    evaluation.to_csv(output / "evaluation.csv", index=False, mode="x")
    demo.ra._require(demo._fingerprints(source) == trace["file_sha256"] and
        demo.ra._digest(trace["cloud_receipt"]) == trace["cloud_receipt_sha256"] and
        all(demo.ra._digest(output / n) == h for n, h in frozen.items()) and
        all(demo.ra._digest(run / n) == h for n, h in model_hashes.items()) and
        demo.ra._digest(manifest_path) == receipt["manifest_sha256"] and
        demo.ra._digest(geometry_path) == plan["geometry_sha256"] and
        demo.ra._digest(receipt_path) == plan["model_receipt_sha256"], "Inputs or pre-reference freeze changed")
    report = {"status": "complete_development_only", "model_fits": 0, "solver_runs": 0, "models_loaded": 9,
        "qualified_confidence": False, "holdouts_scored": False, "production_recommendation": None,
        "n_cells": len(cells), "n_evaluations": len(evaluation), "matched_query_rows": len(candidates),
        "live_ranking_matches_cached_demo": True, "source_sha256": demo.SOURCE_SHA256,
        "input_authentication_and_loading_seconds": input_seconds, "model_hashing_and_loading_seconds": model_load_seconds,
        "reference_csv_read_and_index_seconds": reference_load_seconds, "timings": timing_rows,
        "model_loading_warnings": sorted(loading_warnings), "threadpools": threadpool_info(),
        "numpy_version": np.__version__, "pandas_version": pd.__version__, "pre_reference_sha256": frozen,
        "total_run_seconds": perf_counter() - started,
        "implementation_sha256": {Path(p).name: demo.ra._digest(p) for p in (__file__, demo.__file__)},
        "limitations": ["Repeated-development fixed queries, not novel dataset airfoils or engineering qualification.",
            "Processed geometry reused: raw-coordinate normalization, descriptors, meshes and solver costs NOT measured.",
            "First query call is after imports/loading; later angles reuse warm models. NOT a cold machine benchmark.",
            "Warm screening includes feature assembly, three-member inference, decoding, and ranking; excludes risk estimation.",
            "Point and batch inference timers both exclude request DataFrame construction.",
            "Risk-prioritized R10 is NOT evaluated live; no calibrated confidence or changed review policy.",
            "Lookup is exact in-memory cached data; initial CSV read/index reported separately and shared by both methods.",
            "Break-even assumes equal per-candidate reference costs and zero later deferred reviews, NOT measured solver savings.",
            "Candidates needing later review remain deferred; final reference confirmation is mandatory."]}
    demo.rc._json(output / "summary.json", report)
    demo.rc._json(output / "artifact_hashes.json", {p.name: demo.ra._digest(p) for p in output.iterdir()})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("conditional-run", "selective-run", "geometry", "model-receipt", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model-receipt-sha256", required=True,
                        help="Digest from trusted verification/staging, not from an untrusted model receipt")
    report = run_benchmark(**vars(parser.parse_args()))
    print(json.dumps({k: report[k] for k in ("status", "matched_query_rows", "timings")}, indent=2))


if __name__ == "__main__":
    main()
