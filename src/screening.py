"""Reference-first research batch screening; never a solver or confidence gate."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.data import reference_registry as registry
from src.data.features import assemble_features
from src.data.loaders import _is_number, _oriented_surfaces
from src.geometry.descriptors import describe_profile
from src.geometry.representation import geometry_columns, sample_profile
from src.models.ensemble import SEEDS, aggregate_predictions
from src.models.torch_mlp import RAW_FEATURE_NAMES, TorchMLPRegressor
from src.training.targets import INVERSE_LIMITS

CONVENTIONS = {"alpha_reference": "normalized_chord", "force_axes": "wind",
               "moment_reference": "quarter_chord", "flow": "steady_2d", "transition": "ncrit"}
CONDITIONS = ("Alpha", "Re", "Ncrit", "Mach")
TARGETS = ("Cl", "Cd", "Cm")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(contents):
    return hashlib.sha256(contents).hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _conventions(value):
    _require(isinstance(value, dict) and set(value) == set(CONVENTIONS) and
             all(isinstance(v, str) and v.strip() for v in value.values()), "Explicit reference conventions required")
    return value


def _conditions(row):
    try:
        numeric = all(_is_number(row.get(name)) for name in CONDITIONS)
    except OverflowError:
        numeric = False
    _require(numeric and row["Re"] > 0 and
             row["Ncrit"] > 0 and row["Mach"] >= 0, "Finite Alpha/Re/Ncrit/Mach with positive Re/Ncrit required")
    return tuple(float(row[name]) for name in CONDITIONS)


def prepare_geometry(record, base):
    """Preserve original branch membership; identity/model features are not equivalent hashes."""
    specification = record.get("geometry")
    _require(isinstance(specification, dict), "Explicit geometry specification required")
    kind = specification.get("format")
    if kind == "inline":
        _require(set(specification) == {"format", "upper", "lower"}, "Inline geometry must contain only upper/lower branches")
        upper, lower = specification["upper"], specification["lower"]
        raw_hash = _hash(_json_bytes(specification))
    else:
        _require(kind in {"selig", "lednicer"} and set(specification) == {"format", "path"} and
                 isinstance(specification["path"], str), "Use explicit inline, selig, or lednicer geometry")
        path = (base / specification["path"]).resolve()
        _require(path.is_relative_to(base.resolve()) and path.is_file() and
                 not (base / specification["path"]).is_symlink(), "Geometry file must stay within the request directory")
        contents = path.read_bytes()
        raw_hash = _hash(_json_bytes({"format": kind, "content_sha256": _hash(contents)}))
        text = contents.decode("utf-8-sig")
        parser = registry.parse_selig if kind == "selig" else registry.parse_lednicer
        upper, lower, _ = parser(text)
    branches = []
    for branch in (upper, lower):
        _require(isinstance(branch, (list, np.ndarray)) and len(branch) >= 3 and
                 all(isinstance(point, (list, np.ndarray)) and len(point) == 2 and
                     all(_is_number(float(v)) if isinstance(v, np.number) else _is_number(v) for v in point)
                     for point in branch), "Geometry needs finite numeric two-column branches with at least three points")
        branches.append(np.asarray(branch, dtype=float))
    _, quality = registry._profile(*branches)
    _require(quality["crossing_stations"] == 0 and not quality["zero_thickness_identity_profile"],
             "Crossing or zero-thickness input requires geometry review; no clipping")
    oriented_upper, oriented_lower, swapped = _oriented_surfaces({
        "xss": branches[0][:, 0], "yss": branches[0][:, 1],
        "xps": branches[1][:, 0], "yps": branches[1][:, 1]})
    _require(not quality["normalized_surfaces_swapped"], "Ambiguous chord-frame surface orientation")
    profile = sample_profile(oriented_upper, oriented_lower)
    _require(profile.clipped_stations == 0 and np.max(profile.thickness) > 0, "Unusable sampled geometry; no clipping")
    _require(np.max(np.abs(np.concatenate((profile.thickness, profile.camber)))) <= np.finfo(np.float32).max,
             "Geometry exceeds the model's numeric representation")
    features = {"geometry_id": record["geometry_id"],
        **dict(zip(geometry_columns(), np.concatenate((profile.thickness, profile.camber)))), **describe_profile(profile)}
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray([v for k, v in features.items() if k != "geometry_id"], dtype=np.float32)
    _require(np.isfinite(values).all(), "Geometry descriptors exceed the model's numeric representation")
    return features, {"geometry_sha256": raw_hash, "identity_profile_sha256": quality["profile_sha256"],
        "input_format": kind, "surfaces_swapped_for_features": swapped, "geometry_qualified": False,
        "novelty_status": "not_checked", "identity_screen_only": True}


def load_ensemble(directory, receipt_path, receipt_sha256, fold):
    """Load one explicitly chosen, unpromoted research ensemble from anchored bytes."""
    _require(type(fold) is int and fold in range(3), "Choose fold 0, 1, or 2 explicitly; no winning fold is selected")
    directory = Path(directory).resolve()
    contents = Path(receipt_path).read_bytes()
    _require(_hash(contents) == receipt_sha256, "Model receipt must match an independently trusted SHA256")
    receipt = json.loads(contents)
    manifest_bytes = (directory / "fold_study.json").read_bytes()
    _require(receipt.get("status") == "verified" and receipt.get("verified_member_models") == 18 and
             receipt.get("manifest_sha256") == _hash(manifest_bytes), "Previously verified model manifest required")
    manifest = json.loads(manifest_bytes)
    _require(manifest.get("status") == manifest.get("phase") == "completed" and
        manifest.get("study_variant") == "selective_profile_floor_1pct" and
        manifest.get("production_promotion") is False and manifest.get("target_names") == list(TARGETS) and
        manifest.get("target_transforms") == {"Cl": "identity", "Cd": "log", "Cm": "identity"} and
        manifest.get("canonical_validation_test_used_for_model_apis") is False and
        manifest.get("feature_columns") == list(RAW_FEATURE_NAMES) and manifest["plan"]["seeds"] == list(SEEDS),
        "Only the explicitly verified selective-floor research bundle is supported")
    models, hashes = [], {}
    for seed in SEEDS:
        trial = manifest["trials"][f"fold_{fold}_seed_{seed}_cdp_profile_scaling"]
        name = trial["model_path"]
        path = (directory / name).resolve()
        _require(path.is_relative_to(directory) and not (directory / name).is_symlink() and
                 trial["status"] == trial["evaluation_status"] == "success", "Invalid verified model path/status")
        raw = path.read_bytes()
        _require(receipt["model_sha256"].get(name) == _hash(raw), "Saved model hash mismatch")
        model = joblib.load(io.BytesIO(raw))
        _require(isinstance(model, TorchMLPRegressor) and model.random_state == seed and
            model.input_scaling == "profile_rms_floor_1pct" and model.auxiliary_weight == .1 and model.symmetry_ and
            list(model.feature_names_in_) == list(RAW_FEATURE_NAMES) and tuple(model.target_names) == TARGETS and
            model.training_metadata_ == trial["result"]["training_metadata"], "Saved predictor/scaler contract mismatch")
        models.append(model)
        hashes[name] = _hash(raw)
    return models, {"fold": fold, "member_seeds": list(SEEDS), "weights_sha256": hashes,
        "model_receipt_sha256": receipt_sha256, "manifest_sha256": _hash(manifest_bytes),
        "experimental_unpromoted": True, "confidence_qualified": False}


def _reference_key(geometry_hash, conditions, conventions):
    return geometry_hash, *conditions, _json_bytes(conventions)


def reference_index(payload):
    _require(isinstance(payload, dict) and type(payload.get("schema_version")) is int and
             payload["schema_version"] == 1 and isinstance(payload.get("records"), list), "Reference cache schema_version=1 required")
    index = {}
    for record in payload["records"]:
        allowed = {"geometry_sha256", "conventions", *CONDITIONS, *TARGETS,
                   "reference_id", "source_url", "kind", "notes"}
        _require(isinstance(record, dict) and not (set(record) - allowed),
                 "Unsupported reference-cache fields; transition/physics settings must not be ignored")
        _require(isinstance(record, dict) and isinstance(record.get("geometry_sha256"), str) and
                 len(record["geometry_sha256"]) == 64 and
                 all(c in "0123456789abcdef" for c in record["geometry_sha256"]) and
                 all(_is_number(record.get(t)) for t in TARGETS) and record["Cd"] > 0 and
                 isinstance(record.get("source_url"), str) and record["source_url"].startswith("https://") and
                 isinstance(record.get("reference_id"), str) and bool(record["reference_id"].strip()) and
                 isinstance(record.get("kind"), str) and record["kind"] in {"xfoil", "experiment", "cfd", "synthetic_fixture"},
                 "Invalid cache geometry hash/coefficients/provenance; no rows silently ignored")
        key = _reference_key(record["geometry_sha256"], _conditions(record), _conventions(record.get("conventions")))
        _require(key not in index, "Ambiguous duplicate exact reference records; resolve versions/physics before reuse")
        index[key] = record
    return index


def _predict_isolated(models, features):
    """Bisect failed batches, so one overflowing request cannot poison healthy queries."""
    outputs = np.full((len(models), len(features), len(TARGETS)), np.nan)
    errors, partitions = {}, 0

    def predict(indices):
        nonlocal partitions
        partitions += 1
        try:
            raw = np.stack([model.predict(features.iloc[indices]) for model in models])
            _require(raw.dtype.kind in "iuf" and raw.shape == (len(models), len(indices), len(TARGETS)), "Expected real numeric member output arrays")
        except (ValueError, FloatingPointError) as error:
            if len(indices) == 1:
                errors[indices[0]] = str(error)
            else:
                middle = len(indices) // 2
                predict(indices[:middle])
                predict(indices[middle:])
        else:
            outputs[:, indices, :] = raw.astype(float)

    predict(list(range(len(features))))
    return outputs, errors, partitions


def screen_batch(payload, *, base=Path("."), references=None, model_loader=None, pinned_model=False):
    """Return every request; numerical/physics referrals have no invented rank or score."""
    started = perf_counter()
    _require(not (pinned_model and model_loader is not None), "Choose one model source per screening run")
    _require(isinstance(payload, dict) and type(payload.get("schema_version")) is int and
        payload["schema_version"] == 1 and isinstance(payload.get("geometries"), list) and
        isinstance(payload.get("requests"), list) and len(payload["requests"]) > 0, "Batch schema_version=1 requires geometries and requests")
    conventions = _conventions(payload.get("conventions"))
    geometry, geometry_info, ids = {}, {}, set()
    for record in payload["geometries"]:
        _require(isinstance(record, dict) and isinstance(record.get("geometry_id"), str) and
                 record["geometry_id"].strip() and record["geometry_id"] not in ids, "Unique nonempty geometry IDs required")
        geometry_id = record["geometry_id"]
        ids.add(geometry_id)
        try:
            geometry[geometry_id], geometry_info[geometry_id] = prepare_geometry(record, Path(base))
        except (ValueError, TypeError, IndexError, OverflowError, OSError, UnicodeError) as error:
            geometry_info[geometry_id] = {"geometry_error": str(error), "geometry_qualified": False, "novelty_status": "not_checked"}
    refs = reference_index(references) if references is not None else {}
    rows, model_requests, request_ids, candidate_keys, queries = [], [], set(), set(), {}
    for request in payload["requests"]:
        _require(isinstance(request, dict) and all(isinstance(request.get(k), str) and request[k].strip()
                 for k in ("request_id", "query_id", "geometry_id")), "Every request needs explicit request/query/geometry IDs")
        _require(request["request_id"] not in request_ids and request["geometry_id"] in ids and
                 (request["query_id"], request["geometry_id"]) not in candidate_keys, "Duplicate request/candidate or missing geometry")
        condition = _conditions(request)
        query = request["query_id"]
        _require(query not in queries or queries[query] == condition, "A query pool must have exactly matching operating conditions")
        queries[query] = condition
        request_ids.add(request["request_id"])
        candidate_keys.add((query, request["geometry_id"]))
        row = {k: request[k] for k in ("request_id", "query_id", "geometry_id", *CONDITIONS)}
        row.update(geometry_info[request["geometry_id"]], Cl=None, Cd=None, Cm=None, signed_LD=None,
            raw_log_Cd_std=None, rank=None, shortlisted=False, initial_review=False, deferred=True,
            reference_confirmation_required=True, qualified_confidence=False, automatic_simulation_approved=False,
            status="geometry_referral", evidence_source=None)
        index = len(rows)
        rows.append(row)
        allowed = {"request_id", "query_id", "geometry_id", *CONDITIONS, "notes",
                   "actual_Cl", "actual_Cd", "actual_Cm", "prior_error"}
        unsupported = sorted(set(request) - allowed)
        if unsupported:
            row.update(status="physics_referral", unsupported_fields=unsupported,
                       referral_reason="Unsupported request settings cannot be ignored or matched to free-transition data")
            continue
        if request["geometry_id"] not in geometry:
            continue
        record = refs.get(_reference_key(row["geometry_sha256"], condition, conventions))
        if record is not None:
            row.update({t: float(record[t]) for t in TARGETS}, status="cached_reference", evidence_source="supplied_reference_cache",
                reference_id=record["reference_id"], reference_source_url=record["source_url"], reference_kind=record["kind"],
                reference_data_independently_verified=False)
        elif conventions != CONVENTIONS or request["Mach"] != 0:
            row.update(status="physics_referral", referral_reason="No matching reference; model lacks this physics/convention input")
        elif model_loader is None and not pinned_model:
            row.update(status="reference_needed", referral_reason="No exact cache record or explicitly selected research model")
        else:
            model_requests.append(index)
    prepared = perf_counter()
    bundle, models, inference_partitions = None, [], 0
    if model_requests:
        if pinned_model:
            from src.workbench.model import BUNDLE_SHA256, RUN_ID, SOURCE_SHA256, load_pinned_model, outside_geometry_ranges

            models = [load_pinned_model()]
            bundle = {"name": "pinned_cpu_huber", "run_id": RUN_ID, "source_sha256": SOURCE_SHA256,
                      "weights_sha256": BUNDLE_SHA256, "confidence_qualified": False}
            violations = {gid: outside_geometry_ranges(features) for gid, features in geometry.items()}
            for index in model_requests:
                rows[index]["outside_training_geometry_features"] = violations[rows[index]["geometry_id"]]
        else:
            models, bundle = model_loader()
            _require(len(models) == 3, "Exactly three fixed ensemble members required")
        requests = pd.DataFrame([{k: rows[i][k] for k in ("geometry_id", "Alpha", "Re", "Ncrit")} for i in model_requests])
        features, names = assemble_features(requests, pd.DataFrame(list(geometry.values())))
        _require(names == list(RAW_FEATURE_NAMES), "Raw geometry feature order mismatch")
        features = features[names]
        raw, failures, inference_partitions = _predict_isolated(models, features)
        low, high = np.log(INVERSE_LIMITS)
        valid = np.isfinite(raw).all(axis=(0, 2)) & ((raw[:, :, 1] >= low) & (raw[:, :, 1] <= high)).all(axis=0)
        for j in np.flatnonzero(~valid):
            rows[model_requests[j]].update(status="numerical_referral", referral_reason=failures.get(j,
                "Nonfinite or saturated raw member; no clipping"))
        for j in np.flatnonzero(valid):
            try:
                physical = raw[:, j:j+1].copy()
                physical[:, :, 1] = np.exp(physical[:, :, 1])
                if pinned_model:
                    prediction, spread = physical[0, 0], None
                else:
                    prediction = aggregate_predictions(physical)["prediction"][0]
                    spread = float(raw[:, j, 1].std(ddof=1))
                _require(np.isfinite(prediction).all() and (spread is None or np.isfinite(spread)), "Nonfinite ensemble decoding/disagreement")
            except (ValueError, FloatingPointError, OverflowError) as error:
                rows[model_requests[j]].update(status="numerical_referral", referral_reason=f"Ensemble decoding failed: {error}")
            else:
                rows[model_requests[j]].update({t: float(prediction[k]) for k, t in enumerate(TARGETS)},
                    raw_log_Cd_std=spread, status="surrogate_estimate", evidence_source="pinned_cpu_huber" if pinned_model else "experimental_ensemble",
                    applicability="unqualified", disagreement_is_confidence=False,
                    training_label_conventions_reconciled=False,
                    coefficient_interpretation="source_label_estimates_not_frame_reconciled" if pinned_model else "experimental_source_label_estimates_not_frame_reconciled",
                    referral_reason="Research estimate only; geometry/flow support and final reference confirmation required")
    predicted = perf_counter()
    for row in rows:
        if row["Cd"] is not None:
            score = row["Cl"] / row["Cd"]
            if np.isfinite(score):
                row["signed_LD"] = score
            else:
                row.update(status="numerical_referral", referral_reason="Nonfinite signed L/D; no clipping")
    query_reports = {}
    for query in queries:
        candidates = [row for row in rows if row["query_id"] == query]
        ranked = sorted((r for r in candidates if r["signed_LD"] is not None), key=lambda r: (-r["signed_LD"], r["geometry_id"]))
        for rank, row in enumerate(ranked, 1):
            row.update(rank=rank, shortlisted=rank <= 5, initial_review=rank <= 10, deferred=rank > 10)
        query_reports[query] = {"n_candidates": len(candidates), "n_rankable": len(ranked),
            "unresolved_request_ids": [r["request_id"] for r in candidates if r["signed_LD"] is None],
            "shortlist_ids": [r["geometry_id"] for r in ranked[:5]], "initial_review_ids": [r["geometry_id"] for r in ranked[:10]],
            "small_pool_not_comparable_to_development_benchmark": len(ranked) < 20,
            "mixed_evidence_pool": len({r["evidence_source"] for r in ranked}) > 1,
            "exact_score_ties": [r["geometry_id"] for r in ranked if sum(other["signed_LD"] == r["signed_LD"] for other in ranked) > 1]}
    report = {"schema_version": 1, "status": "complete_research_screening", "conventions": conventions,
        "n_requests": len(rows), "n_geometries": len(ids), "model_fits": 0, "solver_runs": 0,
        "models_loaded": len(models), "reference_cache_hits": sum(r["status"] == "cached_reference" for r in rows),
        "inference_partition_batches": inference_partitions,
        "surrogate_estimates": sum(r["status"] == "surrogate_estimate" for r in rows),
        "queries": query_reports, "model_bundle": bundle, "results": rows,
        "qualified_confidence": False, "automatic_simulation_approved": False,
        "model_target_conventions": {"status": "unreconciled_training_source_labels",
            "requested_conventions_do_not_certify_model_targets": True,
            "physical_normalized_chord_Alpha_Re_and_quarter_chord_Cm_qualified": False},
        "seconds": {"geometry_and_reference_preparation": prepared-started, "model_loading_and_inference": predicted-prepared,
                    "total": perf_counter()-started},
        "limitations": ["No automatic acceptance, confidence guarantee, design rejection, or engineering qualification.",
            "Geometry keys fingerprint supplied inline values or file bytes/format before numeric coercion; no alias or approximate reuse.",
            "Declared matching cache provenance/physics is not independently verified reference truth.",
            "Input representation checks do not prove physical endpoint/chord conventions or full-source novelty.",
            ("Historical validation-selected CPU Huber model." if pinned_model else
             "Model is explicitly selected experimental ensemble; no automatic winner/default promotion."),
            "Training-source alpha/chord/moment conventions remain incompletely reconciled.",
            "Unknown candidates remain unresolved; finite L/D ranking does not establish suitability or qualified support."]}
    json.dumps(report, allow_nan=False)
    return report


def run_screening(requests, output_dir, *, references=None, model_run=None, model_receipt=None,
                  model_receipt_sha256=None, fold=None, pinned_model=False):
    output, requests = Path(output_dir), Path(requests)
    _require(not output.exists() and not output.is_symlink() and
             (model_run is None or not output.resolve().is_relative_to(Path(model_run).resolve())), "Output directory must be fresh and outside the model bundle")
    options = (model_run, model_receipt, model_receipt_sha256, fold)
    _require(not (pinned_model and any(v is not None for v in options)), "Choose the pinned model or the research ensemble")
    _require(all(v is None for v in options) or all(v is not None for v in options), "Provide every model option together, or use reference-only screening")
    raw = requests.read_bytes()
    reference_raw = Path(references).read_bytes() if references is not None else None
    loader = None if model_run is None else lambda: load_ensemble(model_run, model_receipt, model_receipt_sha256, fold)
    report = screen_batch(json.loads(raw), base=requests.resolve().parent,
        references=json.loads(reference_raw) if reference_raw is not None else None, model_loader=loader, pinned_model=pinned_model)
    report["input_sha256"] = {"requests": _hash(raw), "references": _hash(reference_raw) if reference_raw is not None else None}
    report["implementation_sha256"] = _hash(Path(__file__).read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    frame = pd.DataFrame(report["results"])
    for name, table in (("candidates", frame), ("shortlist", frame.loc[frame.shortlisted]),
                        ("initial_review", frame.loc[frame.initial_review]), ("deferred_review", frame.loc[frame.deferred])):
        table.to_csv(output / f"{name}.csv", index=False, mode="x")
    (output / "screening.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    hashes = {p.name: _hash(p.read_bytes()) for p in output.iterdir()}
    (output / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--pinned-model", action="store_true", help="Use the bundled historical CPU Huber model on eligible cache misses.")
    parser.add_argument("--model-run", type=Path)
    parser.add_argument("--model-receipt", type=Path)
    parser.add_argument("--model-receipt-sha256")
    parser.add_argument("--fold", type=int, choices=range(3))
    report = run_screening(**vars(parser.parse_args()))
    print(json.dumps({"status": report["status"], "queries": report["queries"], "models_loaded": report["models_loaded"]}, indent=2))


if __name__ == "__main__":
    main()
