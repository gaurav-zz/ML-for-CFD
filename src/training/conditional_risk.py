"""Frozen cloud-CPU conditional-risk development study, never a confidence gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.geometry import descriptors
from src.training import referral_calibration as rc
from src.training import reliability_analysis as ra

LEARNED = "learned_exceedance_risk"
METHODS = (*rc.METHODS, LEARNED)
SOURCE_SHA256 = "db35561467135a90639bc70cd9b2cd9188b2995df7e66441245f16ec7a54c0b7"
COVERAGE_SHA256 = "2837f276c4d26ed2ecca361000ecea6b54b10a4370ace5d4f3c0395833beecaf"
FEATURE_NAMES = ("Alpha", "alpha_sin", "abs_alpha", "log_Re", "Ncrit", *descriptors.DESCRIPTOR_NAMES,
                 "predicted_Cl", "predicted_log_Cd", "predicted_Cm", "raw_log_Cd_std", ra.DISTANCE, ra.OUTSIDE)
MODEL_PARAMS = dict(max_iter=100, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1,
                    min_samples_leaf=200, early_stopping=False)
LOG_EPSILON = 1e-15


def software_versions():
    return {"python": platform.python_version(), **{name: version(name) for name in
            ("numpy", "pandas", "scikit-learn", "scipy", "joblib")}}


def build_features(frame, geometry, predicted, raw, support):
    """Identity-preserving join and fixed transforms; never inspect truth or fit a scaler."""
    ra._require(set(ra.KEYS).issubset(frame.columns) and frame.columns.is_unique and
                not frame[ra.KEYS].duplicated().any(), "Invalid/duplicate prediction row identities")
    for table in (frame, geometry):
        ra._require("geometry_id" in table and table.columns.is_unique and
                    table.geometry_id.map(lambda item: isinstance(item, str) and bool(item.strip())).all(),
                    "Missing/invalid geometry identity")
    ra._require(set(descriptors.DESCRIPTOR_NAMES).issubset(geometry.columns) and
                not geometry.geometry_id.duplicated().any() and
                set(frame.geometry_id).issubset(set(geometry.geometry_id)), "Missing/duplicate geometry descriptors")
    ra._finite(geometry[list(descriptors.DESCRIPTOR_NAMES)].to_numpy(), (len(geometry), 8), "Geometry descriptors")
    ra._require(len(support) == len(frame) and
                np.array_equal(support.geometry_id.to_numpy(), frame.geometry_id.to_numpy()), "Support row alignment")
    flow = ra._finite(frame[ra.KEYS[1:]].to_numpy(), (len(frame), 3), "Flow features")
    predicted = ra._finite(predicted, (len(frame), 3), "Frozen predictions")
    raw = ra._finite(raw, (len(frame),), "Raw disagreement")
    geo = ra._finite(support[[ra.DISTANCE, ra.OUTSIDE]].to_numpy(), (len(frame), 2), "Geometry support")
    ra._require((flow[:, 1] > 0).all() and (predicted[:, 1] > 0).all(), "Re and predicted Cd must be positive")
    ra._require((raw >= 0).all() and (geo >= 0).all() and
                (geo[:, 1] == np.floor(geo[:, 1])).all(), "Invalid disagreement/distance/outside count")
    shape = geometry.set_index("geometry_id").loc[frame.geometry_id, list(descriptors.DESCRIPTOR_NAMES)].to_numpy()
    values = np.column_stack((flow[:, 0], np.sin(np.deg2rad(flow[:, 0])), np.abs(flow[:, 0]),
        np.log(flow[:, 1]), flow[:, 2], shape, predicted[:, 0], np.log(predicted[:, 1]), predicted[:, 2], raw, geo))
    ra._finite(values, (len(frame), len(FEATURE_NAMES)), "Risk features")
    return pd.DataFrame(values, columns=FEATURE_NAMES)


def partition_geometries(train, fold_ids, fold_plan, frozen_groups):
    rows, identities = rc.partition_geometries(train, fold_ids, fold_plan, frozen_groups)
    ra._require([identities[str(i)]["calibration"]["n_geometries"] for i in range(3)] == [95] * 3 and
                [identities[str(i)]["audit"]["n_geometries"] for i in range(3)] == [96, 96, 95],
                "Frozen evaluation geometry counts mismatch")
    for fold, identity in identities.items():
        original = identity.pop("calibration")
        identity["prior_calibration"] = original
        for name, ids in (("risk_fit", original["geometry_ids"][:48]),
                          ("threshold_calibration", original["geometry_ids"][48:])):
            mask = train.geometry_id.isin(ids).to_numpy()
            rows.loc[mask, "partition"] = name
            identity[name] = {"geometry_ids": ids, "n_geometries": len(ids), "n_rows": int(mask.sum()),
                              "row_sha256": ra._row_hash(train.loc[mask])}
        audit = rows.loc[(rows.fold_id == int(fold)) & (rows.partition == "audit")]
        ra._require(set(audit.geometry_id) == set(identity["audit"]["geometry_ids"]) and
                    ra._row_hash(audit) == identity["audit"]["row_sha256"], "Prior audit changed")
    return rows, identities


def fit_risk(features, relative, hard, geometry_ids, fold, budget):
    """One row-weighted, fixed estimator or an explicit no-fit constant fallback."""
    ra._require(tuple(features.columns) == FEATURE_NAMES and fold in range(3) and budget in rc.BUDGETS,
                "Invalid risk feature/model contract")
    x = ra._finite(features.to_numpy(), (len(features), len(FEATURE_NAMES)), "Risk-fit features")
    relative = ra._finite(relative, (len(x),), "Risk-fit relative error")
    hard, ids = np.asarray(hard), np.asarray(geometry_ids)
    ra._require(hard.shape == ids.shape == relative.shape and hard.dtype.kind == "b" and
                not pd.isna(ids).any() and (relative >= 0).all(), "Invalid risk-fit mask/identities/target")
    eligible, target = ~hard, relative > budget
    y = target[eligible].astype(int)
    counts = np.bincount(y, minlength=2).tolist()
    params = {**MODEL_PARAMS, "random_state": rc.PARTITION_SEED + fold}
    metadata = {"fold_id": fold, "Cd_relative_error_budget": budget, "feature_names": list(FEATURE_NAMES),
        "parameters": params, "software_versions": software_versions(), "weighting": "rows; no class balancing",
        "partition_rows": len(x), "fit_rows": int(eligible.sum()), "excluded_hard_rows": int(hard.sum()),
        "fit_geometries": len(np.unique(ids[eligible])), "class_counts": {"0": counts[0], "1": counts[1]},
        "positive_bearing_geometries": len(np.unique(ids[eligible & target])),
        "prevalence": float(y.mean()) if len(y) else None, "classifier_fitted": False,
        "status": "no_eligible_fit_rows" if not len(y) else "constant_single_class"}
    model, constant = None, float(y[0]) if len(y) else 1.
    if all(counts):
        model = HistGradientBoostingClassifier(**params)
        model.fit(x[eligible], y)
        metadata.update(status="fitted", classifier_fitted=True, exact_estimator_parameters=model.get_params(deep=False))
        constant = None
    return {"model": model, "constant": constant, "metadata": metadata,
        "feature_min": x[eligible].min(axis=0) if eligible.any() else None,
        "feature_max": x[eligible].max(axis=0) if eligible.any() else None}


def predict_risk(bundle, features):
    """Class-1 score and extrapolation flag, with no labels or audit-dependent fitting."""
    ra._require(tuple(features.columns) == FEATURE_NAMES, "Risk feature order mismatch")
    x = ra._finite(features.to_numpy(), (len(features), len(FEATURE_NAMES)), "Risk prediction features")
    model = bundle["model"]
    if model is None or not len(x):
        score = np.full(len(x), bundle["constant"] if model is None else 0., dtype=float)
    else:
        classes = np.asarray(model.classes_)
        ra._require(classes.ndim == 1 and len(classes) == len(np.unique(classes)) and
                    set(classes).issubset({0, 1}) and len(classes), "Invalid risk classifier classes")
        probabilities = ra._finite(model.predict_proba(x), (len(x), len(classes)), "Risk probabilities")
        score = probabilities[:, np.flatnonzero(classes == 1)[0]] if (classes == 1).any() else np.zeros(len(x))
    ra._require(np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all(), "Invalid class-1 score")
    outside = np.ones(len(x), bool) if bundle["feature_min"] is None else (
        (x < bundle["feature_min"]) | (x > bundle["feature_max"])).any(axis=1)
    if outside.any():
        warnings.warn("Risk extrapolation outside risk-fit feature ranges; scores are not calibrated confidence.",
                      RuntimeWarning, stacklevel=2)
    return score, outside


def apply_policy(policy, risk, raw, distance, hard, cdfs):
    if policy["method"] != LEARNED:
        return rc.apply_policy(policy, raw, distance, hard, cdfs)
    risk, _, hard = rc._inputs(risk, risk, hard)
    if policy["threshold"] is None or policy["risk_model_status"] == "no_eligible_fit_rows":
        return np.zeros(len(risk), bool)
    ra._require(np.isfinite(policy["threshold"]) and 0 <= policy["threshold"] <= 1 and
                (risk <= 1).all(), "Invalid learned threshold/score")
    return (risk <= policy["threshold"]) & ~hard


def score_diagnostics(relative, risk, geometry_ids, budget):
    """Development discrimination/reliability diagnostics, not probability calibration."""
    relative = ra._finite(relative, (len(relative),), "Diagnostic relative errors")
    risk = ra._finite(risk, relative.shape, "Diagnostic risk")
    ids, y = np.asarray(geometry_ids), relative > budget
    ra._require(ids.shape == risk.shape and not pd.isna(ids).any() and (relative >= 0).all() and
                ((risk >= 0) & (risk <= 1)).all(), "Invalid score diagnostic inputs")
    clipped = np.clip(risk, LOG_EPSILON, 1 - LOG_EPSILON)
    result = {"n_rows": len(y), "n_geometries": len(np.unique(ids)), "positive_rows": int(y.sum()),
        "positive_bearing_geometries": len(np.unique(ids[y])), "prevalence": float(y.mean()) if len(y) else None,
        "ROC_AUC": float(roc_auc_score(y, risk)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, risk)) if y.any() else None,
        "Brier_score": float(np.mean((risk - y) ** 2)) if len(y) else None,
        "log_loss": float(-np.mean(y * np.log(clipped) + (~y) * np.log1p(-clipped))) if len(y) else None,
        "ROC_status": "defined" if len(np.unique(y)) == 2 else "undefined_one_or_zero_classes",
        "AP_status": "defined" if y.any() else "undefined_no_positive_rows"}
    bins, indices = [], np.minimum((risk * 10).astype(int), 9)
    for index in range(10):
        mask = indices == index
        bins.append({"bin": index, "lower": index / 10, "upper": (index + 1) / 10,
            "rows": int(mask.sum()), "geometries": len(np.unique(ids[mask])),
            "positive_rows": int(y[mask].sum()), "positive_bearing_geometries": len(np.unique(ids[mask & y])),
            "mean_risk": float(risk[mask].mean()) if mask.any() else None,
            "observed_exceedance": float(y[mask].mean()) if mask.any() else None})
    return result, bins


def run_study(selective_run, polars, geometry, split, geometry_coverage, output_dir):
    """Persist plan, fit models, calibrate all policies, then evaluate untouched audit labels."""
    output, source = Path(output_dir), Path(selective_run)
    ra._require(not output.exists() and not output.is_symlink(), "Output directory must be fresh (nonexistent)")
    manifest = json.loads((source / "fold_study.json").read_text())
    metadata = manifest["run_metadata"]
    ra._require(manifest.get("study_variant") == rc.SOURCE_VARIANT and
                metadata.get("created_at_utc") == rc.SOURCE_CREATED_AT and metadata.get("source_sha256") == SOURCE_SHA256,
                "Only the frozen selective source study is permitted")
    ra._require(ra._digest(geometry) == metadata["dataset"]["geometry_sha256"], "Geometry table hash mismatch")
    ra._require(ra._digest(geometry_coverage) == COVERAGE_SHA256, "Fixed geometry coverage hash mismatch")
    train, polars_hash = ra.load_train(polars, split), ra._digest(polars)
    configurations, fold_ids, provenance = ra.load_run(source, train, polars_hash, "selective_scaling")
    record = configurations[rc.CONFIGURATION]
    support = ra.geometry_support(pd.read_csv(geometry_coverage, dtype={"geometry_id": str}), train, fold_ids)
    features = build_features(train, pd.read_csv(geometry, dtype={"geometry_id": str}),
                              record["prediction"], record["raw"], support)
    rows, identities = partition_geometries(train, fold_ids, manifest["plan"]["fold_plan"]["folds"],
                                           json.loads(Path(split).read_text())["split_geometries"])
    distance, ids = support[ra.DISTANCE].to_numpy(), train.geometry_id.to_numpy()
    provenance.update(created_at_utc=rc.SOURCE_CREATED_AT, study_variant=rc.SOURCE_VARIANT,
        array_fingerprints=record["array_fingerprints"],
        trial_config_sha256=hashlib.sha256(json.dumps(record["trial_configs"], sort_keys=True).encode()).hexdigest())
    plan = {"schema_version": 1, "status": "development_only", "qualified_confidence": False,
        "production_policy_recommendation": None, "source": provenance, "configuration": rc.CONFIGURATION,
        "feature_names": FEATURE_NAMES, "transforms": "sin(Alpha*pi/180), abs(Alpha), natural log(Re), natural log(predicted Cd); no learned scaling",
        "model": "sklearn.ensemble.HistGradientBoostingClassifier", "model_parameters": MODEL_PARAMS,
        "random_states": [rc.PARTITION_SEED + i for i in range(3)], "maximum_risk_fits": 9,
        "methods": METHODS, "Cd_relative_error_budgets": rc.BUDGETS, "empirical_risk_caps": rc.RISK_CAPS,
        "quantiles": rc.QUANTILES, "quantile_method": "lower", "minimum_calibration_geometries": rc.MIN_SUPPORT,
        "selection": "max accepted rows, tie lower threshold then quantile; no policy refers all; no audit tuning",
        "weighting": "rows; no class balancing", "hard_referral": "any raw-member clipping, all methods",
        "cdf": "eligible threshold-calibration inputs only; combined closed min/max support from referral_calibration",
        "geometry_support": "fixed broad-floor fit/reflection proxy, not exact selective-surrogate support",
        "zero_eligible_fit": "constant score 1, no classifier fit, learned policy always refers",
        "single_class_fit": "constant observed class, no classifier fit; ordinary threshold calibration",
        "software_versions": software_versions(), "log_loss_epsilon": LOG_EPSILON,
        "probability_bins": "10 fixed bins [i/10,(i+1)/10), last includes 1; descriptive only",
        "inputs": {key: {"path": str(path), "sha256": ra._digest(path)} for key, path in
                   (("polars", polars), ("geometry", geometry), ("split", split), ("geometry_coverage", geometry_coverage))},
        "implementation_sha256": {Path(path).name: ra._digest(path) for path in
                                   (__file__, rc.__file__, ra.__file__, descriptors.__file__)},
        "limitations": ["Inspected development folds, correlated rows and small geometry support; no blind confirmation.",
            "Predicted risk is not calibrated probability or confidence; neither are empirical risk caps.",
            "Risk extrapolation is flagged, not automatically referred or certified by a low score.",
            "No surrogate refit, holdout scoring, solver run, method selection, tuning or production recommendation."]}
    output.mkdir(parents=True, exist_ok=False)
    rows.to_csv(output / "partitions.csv", index=False)
    rc._json(output / "partitions.json", identities)
    plan["partition_sha256"] = {name: ra._digest(output / name) for name in ("partitions.csv", "partitions.json")}
    rc._json(output / "frozen_plan.json", plan)
    positions = {(fold, phase): np.flatnonzero((rows.fold_id == fold) & (rows.partition == phase))
                 for fold in range(3) for phase in ("risk_fit", "threshold_calibration", "audit")}
    models, model_records, replay, phase_prevalence = {}, [], {}, []
    for fold in range(3):
        pos = positions[fold, "risk_fit"]
        _, relative = ra.error_metrics(train.iloc[pos][ra.TARGETS].to_numpy(), record["prediction"][pos], ~record["hard"][pos])
        for budget in rc.BUDGETS:
            bundle = fit_risk(features.iloc[pos], relative, record["hard"][pos], ids[pos], fold, budget)
            filename = f"risk_model_fold_{fold}_budget_{budget:g}.joblib"
            joblib.dump(bundle, output / filename)
            models[fold, budget] = bundle
            model_records.append({**bundle["metadata"], "file": filename, "sha256": ra._digest(output / filename)})
            score, outside = predict_risk(bundle, features.iloc[pos])
            replay[f"fold_{fold}_risk_fit_budget_{budget:g}"] = score
            replay[f"fold_{fold}_risk_fit_outside_budget_{budget:g}"] = outside
        replay[f"fold_{fold}_risk_fit_positions"] = pos
    rc._json(output / "risk_models.json", {"models": model_records, "software_versions": plan["software_versions"]})

    policies, candidates, fold_cdfs, references = [], [], {}, {}
    for fold in range(3):
        pos = positions[fold, "threshold_calibration"]
        raw, geo, hard = record["raw"][pos], distance[pos], record["hard"][pos]
        cdfs = rc.fit_cdfs(raw, geo, hard)
        fold_cdfs[fold] = cdfs
        references.update({f"fold_{fold}_{key}": value for key, value in cdfs.items()})
        scores, _ = rc.transform_scores(raw, geo, hard, cdfs)
        _, relative = ra.error_metrics(train.iloc[pos][ra.TARGETS].to_numpy(), record["prediction"][pos], ~hard)
        replay[f"fold_{fold}_threshold_calibration_positions"] = pos
        for budget in rc.BUDGETS:
            bundle = models[fold, budget]
            score, outside = predict_risk(bundle, features.iloc[pos])
            replay[f"fold_{fold}_threshold_calibration_budget_{budget:g}"] = score
            replay[f"fold_{fold}_threshold_calibration_outside_budget_{budget:g}"] = outside
            phase_prevalence.append({"fold_id": fold, "phase": "threshold_calibration", "Cd_relative_error_budget": budget,
                "eligible_rows": int((~hard).sum()), "positive_rows": int(((relative > budget) & ~hard).sum()),
                "eligible_geometries": len(np.unique(ids[pos][~hard])),
                "positive_bearing_geometries": len(np.unique(ids[pos][(relative > budget) & ~hard])),
                "prevalence": float((relative[~hard] > budget).mean()) if (~hard).any() else None})
            for method, values in {**scores, LEARNED: score}.items():
                unavailable = method == LEARNED and bundle["metadata"]["status"] == "no_eligible_fit_rows"
                for cap in rc.RISK_CAPS:
                    policy, grid = rc.select_threshold(values, np.ones(len(hard), bool) if unavailable else hard,
                        relative, ids[pos], budget, cap, min_support=rc.MIN_SUPPORT)
                    common = {"fold_id": fold, "method": method, "Cd_relative_error_budget": budget, "empirical_risk_cap": cap}
                    policies.append({**common, **policy, "risk_model_status": bundle["metadata"]["status"] if method == LEARNED else None})
                    candidates.extend({**common, **item} for item in grid)
    pd.DataFrame(candidates, columns=["fold_id", "method", "Cd_relative_error_budget", "empirical_risk_cap", "quantile",
        "threshold", "accepted_rows", "accepted_geometries", "FN", "conditional_risk", "eligible", "selected"]
        ).to_csv(output / "calibration_candidates.csv", index=False)
    np.savez_compressed(output / "score_cdfs.npz", **references)
    np.savez_compressed(output / "selection_scores.npz", **replay)
    rc._json(output / "selected_policies.json", {"status": "development_only", "qualified_confidence": False,
        "policies": policies, "cdf_file": "score_cdfs.npz", "model_manifest": "risk_models.json",
        "frozen_artifact_sha256": {name: ra._digest(output / name) for name in
            ("score_cdfs.npz", "selection_scores.npz", "risk_models.json", "frozen_plan.json")}})

    # All models, thresholds and CDFs are frozen before even computing audit risk scores.
    audit_replay = {}
    for fold in range(3):
        pos = positions[fold, "audit"]
        audit_replay[f"fold_{fold}_positions"] = pos
        for budget in rc.BUDGETS:
            score, outside = predict_risk(models[fold, budget], features.iloc[pos])
            audit_replay[f"fold_{fold}_budget_{budget:g}"] = score
            audit_replay[f"fold_{fold}_outside_budget_{budget:g}"] = outside
    np.savez_compressed(output / "audit_scores.npz", **audit_replay)
    summaries, baselines, full, audit_rows, classification, probability_bins = [], [], [], [], [], []
    for fold in range(3):
        pos = positions[fold, "audit"]
        actual, prediction = train.iloc[pos][ra.TARGETS].to_numpy(), record["prediction"][pos]
        raw, geo, hard = record["raw"][pos], distance[pos], record["hard"][pos]
        common = {"fold_id": fold, "row_sha256": ra._row_hash(train.iloc[pos]), "hard_referral_rows": int(hard.sum())}
        detail = rows.iloc[pos].copy()
        scores, outside = rc.transform_scores(raw, geo, hard, fold_cdfs[fold])
        for key, value in scores.items():
            detail[key] = value
        detail["hard_referral"], detail["combined_outside_calibration_support"] = hard, outside
        _, relative = ra.error_metrics(actual, prediction, np.ones(len(pos), bool))
        for index, target in enumerate(ra.TARGETS):
            detail[f"actual_{target}"], detail[f"predicted_{target}"] = actual[:, index], prediction[:, index]
        for budget in rc.BUDGETS:
            risk = audit_replay[f"fold_{fold}_budget_{budget:g}"]
            outside = audit_replay[f"fold_{fold}_outside_budget_{budget:g}"]
            detail[f"risk_budget_{budget:g}"], detail[f"risk_extrapolation_budget_{budget:g}"] = risk, outside
            metrics, bins = score_diagnostics(relative, risk, ids[pos], budget)
            key = {**common, "Cd_relative_error_budget": budget}
            classification.append({**key, **metrics, "risk_extrapolation_rows": int(outside.sum())})
            probability_bins.extend({**key, **item} for item in bins)
            baselines.append({**key, "baseline": "no_referral_same_audit_rows",
                **rc.diagnostics(actual, prediction, ids[pos], np.ones(len(pos), bool), budget)})
        for policy in (item for item in policies if item["fold_id"] == fold):
            budget, cap = policy["Cd_relative_error_budget"], policy["empirical_risk_cap"]
            accepted = apply_policy(policy, audit_replay[f"fold_{fold}_budget_{budget:g}"], raw, geo, hard, fold_cdfs[fold])
            summaries.append({**common, **policy, **rc.diagnostics(actual, prediction, ids[pos], accepted, budget)})
            detail[f"accept_{policy['method']}_budget_{budget:g}_cap_{cap:g}"] = accepted
        audit_rows.append(detail)
    for fold in (-1, 0, 1, 2):
        pos = np.flatnonzero(np.ones(len(train), bool) if fold == -1 else fold_ids == fold)
        for budget in rc.BUDGETS:
            full.append({"fold_id": fold, "population": "all_oof" if fold == -1 else "full_original_evaluation_fold",
                "Cd_relative_error_budget": budget, "row_sha256": ra._row_hash(train.iloc[pos]),
                "hard_referral_rows": int(record["hard"][pos].sum()), **rc.diagnostics(train.iloc[pos][ra.TARGETS].to_numpy(),
                    record["prediction"][pos], ids[pos], np.ones(len(pos), bool), budget)})
    tables = {"audit_summary": pd.DataFrame(summaries), "audit_baseline": pd.DataFrame(baselines),
        "full_row_summary": pd.DataFrame(full), "audit_rows": pd.concat(audit_rows, ignore_index=True),
        "risk_classification": pd.DataFrame(classification), "risk_probability_bins": pd.DataFrame(probability_bins),
        "calibration_prevalence": pd.DataFrame(phase_prevalence)}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    report = {**plan, "status": "complete_development_only", "surrogate_fits": 0, "solver_runs": 0,
        "holdouts_scored": False, "risk_models_fitted": sum(item["classifier_fitted"] for item in model_records),
        "n_policies": len(policies), "n_rows": len(train), "n_geometries": train.geometry_id.nunique(),
        "risk_models": model_records, "audit_summary": summaries, "audit_baseline": baselines, "full_row_summary": full,
        "risk_classification": classification, "definitions": {"positive": "Cd relative error strictly exceeds budget",
            "conditional_risk": "FN/(FN+TN)", "FPR": "FP/(FP+TN)", "missed_referral_rate": "FN/(TP+FN)",
            "unnecessary_fraction_among_referrals": "FP/(TP+FP)", "undefined_denominators": None},
        "artifact_sha256": {path.name: ra._digest(path) for path in sorted(output.iterdir()) if path.is_file()}}
    rc._json(output / "summary.json", report)
    return tables, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selective-run", "polars", "geometry", "split", "geometry-coverage", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    tables, _ = run_study(**vars(parser.parse_args()))
    print(tables["audit_summary"][["fold_id", "method", "Cd_relative_error_budget", "empirical_risk_cap",
                                  "status", "actual_coverage", "conditional_risk"]].to_string(index=False))
    print("Development-only conditional risk; no calibrated confidence or production recommendation.")


if __name__ == "__main__":
    main()
