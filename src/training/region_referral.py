"""Frozen complete-sampled-region referral research; no inference, fitting or qualification."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.training import conditional_risk as cr
from src.training import referral_calibration as rc
from src.training import region_analysis as region
from src.training import reliability_analysis as ra

CONDITIONAL_SHA256 = "a48d0ffbf845fd044d1b05884a439e12e4e5b5c0394acd27ad5812cc3886fb7c"
METHOD = "complete_region_max_learned_risk"
KEYS = region.GROUPS["region"]
PHASE = "threshold_calibration"


def _region_inputs(frame, budget):
    ra._require(budget in rc.BUDGETS and frame.columns.is_unique, "Invalid budget/columns")
    work = frame[ra.KEYS].copy()
    ra._require(work.geometry_id.map(lambda x: isinstance(x, str) and bool(x.strip())).all()
                and not work.duplicated().any(), "Invalid/duplicate region identities")
    ra._finite(work[ra.KEYS[1:]].to_numpy(), (len(work), 3), "Region coordinates")
    ra._require(work.Re.gt(0).all(), "Re must be positive")
    work["alpha_band"] = region.alpha_bands(work.Alpha.to_numpy())
    score = ra._finite(frame[f"risk_budget_{budget:g}"].to_numpy(), (len(frame),), "Learned score")
    ra._require(((score >= 0) & (score <= 1)).all(), "Learned score must be in [0,1]")
    work["score"], work["hard_referral"] = score, region.frozen_boolean(frame.hard_referral)
    return work


def region_scores(frame, budget):
    """Input-only maxima over ALL sampled points, including hard-referral points."""
    return _region_inputs(frame, budget).groupby(KEYS, sort=True, observed=True).agg(
        n_rows=("score", "size"), score=("score", "max"), hard_referral=("hard_referral", "max")).reset_index()


def apply_policy(frame, policy):
    work = _region_inputs(frame, policy["Cd_relative_error_budget"])
    threshold = policy["threshold"]
    if threshold is None:
        return np.zeros(len(work), bool)
    ra._require(np.isfinite(threshold) and 0 <= threshold <= 1, "Invalid region threshold")
    maxima = work.groupby(KEYS, sort=False, observed=True)[["score", "hard_referral"]].transform("max")
    return (maxima.score.le(threshold) & ~maxima.hard_referral).to_numpy()


def select_threshold(groups, budget, cap, *, min_support=rc.MIN_SUPPORT, unavailable=False):
    """Reuse the exhaustive selector with one observation per region, not per point."""
    ra._require(budget in rc.BUDGETS and cap in rc.RISK_CAPS, "Only frozen budgets/caps permitted")
    score = ra._finite(groups.score.to_numpy(), (len(groups),), "Region score")
    ra._require(((score >= 0) & (score <= 1)).all(), "Region score must be in [0,1]")
    hard = region.frozen_boolean(groups.hard_referral) | unavailable
    policy, grid = rc.select_threshold(score, hard, groups.max_relative_error.to_numpy(),
        groups.geometry_id.to_numpy(), budget, cap, min_support=min_support)
    if not grid:
        grid = [dict(quantile=q, threshold=None, accepted_rows=0, accepted_geometries=0,
                     FN=0, conditional_risk=None, eligible=False, selected=False) for q in rc.QUANTILES]
    policy = {k.replace("accepted_rows", "accepted_regions"): v for k, v in policy.items()}
    grid = [{k.replace("accepted_rows", "accepted_regions"): v for k, v in item.items()} for item in grid]
    return policy, grid


def calibrate_rows(calibration, point_policies, *, min_support=rc.MIN_SUPPORT):
    ra._require(calibration.partition.eq(PHASE).all(), "Only threshold-calibration labels permitted")
    ra._require(all(p["method"] == cr.LEARNED for p in point_policies) and
                calibration.groupby("geometry_id").fold_id.nunique().eq(1).all(), "Invalid controls/cross-fold geometry")
    policies, candidates = [], []
    for fold, frame in calibration.groupby("fold_id", sort=True):
        actual = frame[[f"actual_{t}" for t in ra.TARGETS]].to_numpy()
        predicted = frame[[f"predicted_{t}" for t in ra.TARGETS]].to_numpy()
        ra._require((predicted[:, 1] > 0).all(), "Predicted Cd must be positive")
        _, relative = ra.error_metrics(actual, predicted, np.ones(len(frame), bool))
        for budget in rc.BUDGETS:
            work = _region_inputs(frame, budget).assign(relative=relative)
            groups = region_scores(frame, budget).merge(work.groupby(KEYS, observed=True).relative.max()
                .rename("max_relative_error").reset_index(), on=KEYS, validate="one_to_one")
            for cap in rc.RISK_CAPS:
                control = next(p for p in point_policies if p["fold_id"] == fold and
                               p["Cd_relative_error_budget"] == budget and p["empirical_risk_cap"] == cap)
                policy, grid = select_threshold(groups, budget, cap, min_support=min_support,
                    unavailable=control["risk_model_status"] == "no_eligible_fit_rows")
                key = dict(fold_id=int(fold), method=METHOD, Cd_relative_error_budget=budget, empirical_risk_cap=cap)
                policies.append({**key, **policy, "risk_model_status": control["risk_model_status"]})
                candidates.extend({**key, **item} for item in grid)
    return policies, pd.DataFrame(candidates)


def _authenticate(source):
    """Read metadata and hash bytes, but do not access stored audit metrics or labels."""
    report = json.loads((source / "summary.json").read_text())
    plan = json.loads((source / "frozen_plan.json").read_text())
    selected = json.loads((source / "selected_policies.json").read_text())
    cloud = json.loads((source.parent / "cloud-validation.json").read_text())
    ra._require(report.get("status") == "complete_development_only" and
        report.get("surrogate_fits") == report.get("solver_runs") == 0 and report.get("holdouts_scored") is False
        and report.get("qualified_confidence") is False and report.get("production_policy_recommendation") is None
        and report.get("source", {}).get("source_sha256") == cr.SOURCE_SHA256
        and cloud.get("source_sha256") == CONDITIONAL_SHA256 and cloud.get("status") == "execution_completed"
        and cloud.get("surrogate_fits") == cloud.get("solver_runs") == 0, "Invalid completed source/hash")
    ra._require((report.get("n_rows"), report.get("n_geometries"), report.get("n_policies")) ==
                (region.FULL_ROWS, region.FULL_GEOMETRIES, 72), "Source population/policy count mismatch")
    digests = report["artifact_sha256"]
    required = {"partitions.csv", "partitions.json", "selection_scores.npz", "audit_scores.npz", "score_cdfs.npz",
                "risk_models.json", "frozen_plan.json", "selected_policies.json", "audit_rows.csv",
                "audit_summary.csv", "audit_baseline.csv", "full_row_summary.csv"}
    ra._require(required.issubset(digests), "Missing source digests")
    for name, digest in digests.items():
        path = source / name
        ra._require(Path(name).name == name and path.is_file() and not path.is_symlink()
                    and ra._digest(path) == digest, f"Source artifact SHA256 mismatch: {name}")
    ra._require(plan.get("status") == selected.get("status") == "development_only" and
        all(report.get(k) == v for k, v in plan.items() if k != "status"), "Source plan mismatch")
    for hashes in (plan["partition_sha256"], selected["frozen_artifact_sha256"]):
        ra._require(all(digests.get(k) == v for k, v in hashes.items()), "Frozen digest reference mismatch")
    expected = {(f, m, b, c) for f in range(3) for m in cr.METHODS for b in rc.BUDGETS for c in rc.RISK_CAPS}
    ra._require(len(selected["policies"]) == 72 and
        {tuple(p[k] for k in region.POLICY_KEYS) for p in selected["policies"]} == expected, "Frozen policy grid mismatch")
    controls = [p for p in selected["policies"] if p["method"] == cr.LEARNED]
    ra._require(all(p.get("status") in ("selected", "no_eligible_threshold") and
        ((p.get("threshold") is None) == (p["status"] == "no_eligible_threshold")) and
        (p["threshold"] is None or (np.isfinite(p["threshold"]) and 0 <= p["threshold"] <= 1)) and
        p.get("risk_model_status") in ("fitted", "constant_single_class", "no_eligible_fit_rows") for p in controls),
        "Invalid frozen learned policy")
    models = json.loads((source / "risk_models.json").read_text())["models"]
    ra._require(len(models) == 9 and {(m["fold_id"], m["Cd_relative_error_budget"]) for m in models} ==
                {(f, b) for f in range(3) for b in rc.BUDGETS}, "Risk metadata grid mismatch")
    for model in models:
        ra._require(digests.get(model["file"]) == model["sha256"] and
            model["feature_names"] == plan["feature_names"], "Risk model metadata/hash mismatch")
        for p in controls:
            if (p["fold_id"], p["Cd_relative_error_budget"]) == (model["fold_id"], model["Cd_relative_error_budget"]):
                ra._require(p["risk_model_status"] == model["status"], "Risk model status mismatch")
    return report, controls


def load_inputs(conditional_run, selective_run, polars, split):
    source = Path(conditional_run)
    report, controls = _authenticate(source)
    for key, path in (("polars", polars), ("split", split)):
        ra._require(ra._digest(path) == report["inputs"][key]["sha256"], f"Source {key} hash mismatch")
    train = ra.load_train(polars, split)
    configs, folds, provenance = ra.load_run(selective_run, train, ra._digest(polars), "selective_scaling")
    record = configs[rc.CONFIGURATION]
    manifest = json.loads((Path(selective_run) / "fold_study.json").read_text())
    ra._require(manifest["study_variant"] == rc.SOURCE_VARIANT and
        manifest["run_metadata"]["created_at_utc"] == rc.SOURCE_CREATED_AT and
        provenance["source_sha256"] == cr.SOURCE_SHA256 and
        all(provenance[k] == report["source"][k] for k in ("manifest_sha256", "source_sha256", "partition_row_hashes"))
        and record["array_fingerprints"] == report["source"]["array_fingerprints"] and
        hashlib.sha256(json.dumps(record["trial_configs"], sort_keys=True).encode()).hexdigest() ==
        report["source"]["trial_config_sha256"], "Frozen selective source evidence mismatch")
    expected, identities = cr.partition_geometries(train, folds, manifest["plan"]["fold_plan"]["folds"],
        json.loads(Path(split).read_text())["split_geometries"])
    parts = pd.read_csv(source / "partitions.csv", dtype={"geometry_id": str}, float_precision="round_trip")
    ra._require(parts.equals(expected) and identities == json.loads((source / "partitions.json").read_text()),
                "Original partitions/identities/hash mismatch")
    frames = []
    with np.load(source / "selection_scores.npz", allow_pickle=False) as selection, \
            np.load(source / "audit_scores.npz", allow_pickle=False) as audit, \
            np.load(source / "score_cdfs.npz", allow_pickle=False) as cdfs:
        for fold in range(3):
            fit = np.flatnonzero(parts.fold_id.eq(fold) & parts.partition.eq("risk_fit"))
            ra.validate_alignment(train, selection[f"fold_{fold}_risk_fit_positions"], fit)
            for component in ("raw", "geometry"):
                reference = cdfs[f"fold_{fold}_{component}"]
                ra._finite(reference, (len(reference),), "Source CDF")
                ra._require((reference >= 0).all() and (np.diff(reference) >= 0).all(), "Invalid source CDF")
            ra._require(len(cdfs[f"fold_{fold}_raw"]) == len(cdfs[f"fold_{fold}_geometry"]), "Source CDF length mismatch")
            for phase in (PHASE, "audit"):
                pos = np.flatnonzero(parts.fold_id.eq(fold) & parts.partition.eq(phase))
                archive, prefix = (selection, f"fold_{fold}_{PHASE}") if phase == PHASE else (audit, f"fold_{fold}")
                ra.validate_alignment(train, archive[f"{prefix}_positions"], pos)
                frame = parts.iloc[pos].copy()
                frame["hard_referral"], frame["raw_log_Cd_std"] = record["hard"][pos], record["raw"][pos]
                for budget in rc.BUDGETS:
                    frame[f"risk_budget_{budget:g}"] = archive[f"{prefix}_budget_{budget:g}"]
                    if phase == "audit":
                        frame[f"risk_extrapolation_budget_{budget:g}"] = region.frozen_boolean(archive[f"{prefix}_outside_budget_{budget:g}"])
                    region_scores(frame, budget)
                if phase == PHASE:
                    ra._require(np.array_equal(cdfs[f"fold_{fold}_raw"], np.sort(record["raw"][pos][~record["hard"][pos]])),
                                "Calibration CDF/raw evidence mismatch")
                    for i, target in enumerate(ra.TARGETS):
                        frame[f"actual_{target}"] = train.iloc[pos][target].to_numpy()
                        frame[f"predicted_{target}"] = record["prediction"][pos, i]
                frames.append(frame)
    inputs = pd.concat(frames, ignore_index=True)
    return inputs, train, record, controls, report


def validate_audit_alignment(rows, inputs, train, record):
    """Compare coefficients, score and hard evidence by canonical position after freezing."""
    expected = inputs.loc[inputs.partition.eq("audit")].sort_values("canonical_train_position").reset_index(drop=True)
    rows = rows.sort_values("canonical_train_position").reset_index(drop=True)
    ra._require(rows[region.IDENTITY].equals(expected[region.IDENTITY]), "Audit identity alignment mismatch")
    pos = rows.canonical_train_position.to_numpy()
    for columns, values in (([f"actual_{t}" for t in ra.TARGETS], train.iloc[pos][ra.TARGETS].to_numpy()),
                            ([f"predicted_{t}" for t in ra.TARGETS], record["prediction"][pos])):
        ra._require(np.allclose(rows[columns].to_numpy(), values, rtol=1e-12, atol=1e-14), "Audit truth/prediction alignment mismatch")
    ra._require(np.array_equal(rows.hard_referral, record["hard"][pos]) and
                np.array_equal(rows.raw_log_Cd_std, record["raw"][pos]), "Audit hard/raw evidence mismatch")
    for budget in rc.BUDGETS:
        column = f"risk_budget_{budget:g}"
        ra._require(np.array_equal(rows[column], expected[column]), "Audit learned score alignment mismatch")
        column = f"risk_extrapolation_budget_{budget:g}"
        ra._require(np.array_equal(rows[column], expected[column]), "Audit extrapolation evidence mismatch")
    return rows


def group_confusion(table, budget):
    """Partial point-control regions require referral, not complete-region acceptance."""
    matrix = ra.sensitivity(table.max_relative_error.to_numpy(), table.retention.eq("fully_retained").to_numpy(), budget)
    return {**{f"group_{k}": matrix[k] for k in ("TP", "FN", "FP", "TN")},
            "group_conditional_risk": matrix["false_accept_fraction_among_retained"],
            "group_missed_referral_rate": matrix["FN_rate_among_unsafe"],
            "group_unnecessary_fraction_among_referrals": matrix["unnecessary_fraction_among_referrals"],
            "group_FPR": matrix["FP"] / (matrix["FP"] + matrix["TN"]) if matrix["FP"] + matrix["TN"] else None}


def evaluate_audit(rows, policies, controls):
    rows = region.validate_rows(rows, controls)
    tables = {name: [] for name in ("audit_summary", "point_control_summary", "audit_baseline",
                                   "region_metrics", "per_geometry", "per_polar")}
    details = []
    for fold, frame in rows.groupby("fold_id", sort=True):
        frame = frame.copy()
        actual, predicted = (frame[[f"{kind}_{t}" for t in ra.TARGETS]].to_numpy() for kind in ("actual", "predicted"))
        ids, all_rows = frame.geometry_id.to_numpy(), np.ones(len(frame), bool)
        _, frame["relative_error"] = ra.error_metrics(actual, predicted, all_rows)
        for budget in rc.BUDGETS:
            baseline = region.group_metrics(frame, KEYS, all_rows, budget)
            tables["audit_baseline"].append(dict(fold_id=int(fold), Cd_relative_error_budget=budget,
                row_sha256=ra._row_hash(frame), **rc.diagnostics(actual, predicted, ids, all_rows, budget),
                **group_confusion(baseline, budget), n_regions=len(baseline)))
        for policy in (p for p in policies if p["fold_id"] == fold):
            budget, cap = policy["Cd_relative_error_budget"], policy["empirical_risk_cap"]
            control = next(p for p in controls if p["fold_id"] == fold and
                           p["Cd_relative_error_budget"] == budget and p["empirical_risk_cap"] == cap)
            candidate = apply_policy(frame, policy)
            frame[region.acceptance_column(policy)] = candidate
            for arm, p, accepted in (("complete_region", policy, candidate),
                                    ("point_control", control, frame[region.acceptance_column(control)].to_numpy())):
                key = {k: p[k] for k in region.POLICY_KEYS}
                key["arm"] = arm
                summary = {**p, **key, "row_sha256": ra._row_hash(frame),
                    **rc.diagnostics(actual, predicted, ids, accepted, budget)}
                for name, keys in (("region", KEYS), ("geometry", region.GROUPS["geometry"]), ("polar", region.GROUPS["polar"])):
                    table = region.group_metrics(frame, keys, accepted, budget)
                    table["reference_requests"] = table.retention.ne("fully_retained").astype(int)
                    summary.update({f"{name}_{k}": v for k, v in region.group_summary(table).items()})
                    summary[f"{name}_reference_requests"] = int(table.reference_requests.sum())
                    if name == "region":
                        table = table.merge(region_scores(frame, budget).drop(columns="n_rows"), on=KEYS, validate="one_to_one")
                        table["positive"], table["accepted"] = table.max_relative_error.gt(budget), table.retention.eq("fully_retained")
                        summary.update(group_confusion(table, budget))
                    tables["region_metrics" if name == "region" else f"per_{name}"].append(table.assign(**key))
                risk = summary["group_conditional_risk"]
                summary["group_cap_met"] = None if risk is None else risk <= cap
                risk = summary["conditional_risk"]
                summary["point_cap_met"] = None if risk is None else risk <= cap
                tables["audit_summary" if arm == "complete_region" else "point_control_summary"].append(summary)
        details.append(frame)
    return {**{name: pd.concat(values, ignore_index=True) if name in ("region_metrics", "per_geometry", "per_polar")
               else pd.DataFrame(values) for name, values in tables.items()}, "audit_rows": pd.concat(details, ignore_index=True)}


def run_study(conditional_run, selective_run, polars, split, output_dir):
    output, source = Path(output_dir), Path(conditional_run)
    ra._require(not output.exists() and not output.is_symlink(), "Output directory must be fresh (nonexistent)")
    inputs, train, record, controls, original = load_inputs(source, selective_run, polars, split)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("partitions.csv", "partitions.json"):
        shutil.copyfile(source / name, output / name)
    for name in ("selection_scores.npz", "audit_scores.npz", "score_cdfs.npz", "risk_models.json", "selected_policies.json"):
        shutil.copyfile(source / name, output / f"source_{name}")
    plan = dict(schema_version=1, status="development_only", qualified_confidence=False,
        production_policy_recommendation=None, surrogate_fits=0, risk_fits=0, solver_runs=0, holdouts_scored=False,
        method=METHOD, region_keys=KEYS, alpha_bands=dict(zip(region.BANDS, ("(-inf,-10]", "(-10,0]", "(0,10]", "(10,inf)"))),
        Cd_relative_error_budgets=rc.BUDGETS,
        empirical_risk_caps=rc.RISK_CAPS, quantiles=rc.QUANTILES, quantile_method="lower",
        weighting="equal eligible calibration regions for quantiles and retained risk; never row weighted",
        minimum_calibration_geometries=rc.MIN_SUPPORT, selection="maximum accepted regions; tie lower threshold then quantile",
        positive="ANY sampled point Cd relative error > budget", score="maximum frozen learned score over ALL region points",
        hard_referral="ANY hard point refers whole region", group_conditional_risk="FN/(FN+TN); empty is undefined",
        group_confusion="TP=bad region referred; FN=bad region completely retained; FP=good region referred; TN=good region completely retained",
        point_control="unchanged original learned point acceptances; partial regions require reference",
        cost_proxy="geometry/polar/region reference-request counts only; no solver performance claim",
        source_full_oof_rows=len(train), source_full_oof_geometries=int(train.geometry_id.nunique()),
        source={"conditional_summary_sha256": ra._digest(source / "summary.json"),
            "conditional_source_sha256": CONDITIONAL_SHA256, "selective": original["source"],
            "artifact_sha256": original["artifact_sha256"], "implementation_sha256": original["implementation_sha256"],
            "inputs": original["inputs"],
            "cloud_validation_sha256": ra._digest(source.parent / "cloud-validation.json")},
        inputs={k: {"path": str(p), "sha256": ra._digest(p)} for k, p in (("polars", polars), ("split", split))},
        implementation_sha256={Path(p).name: ra._digest(p) for p in (__file__, rc.__file__, cr.__file__, ra.__file__, region.__file__)},
        partition_sha256={name: ra._digest(output / name) for name in ("partitions.csv", "partitions.json")},
        limitations=["Previously inspected development audit; no confidence or production qualification.",
                    "Complete means all AVAILABLE samples, not continuous or unobserved-condition coverage."])
    rc._json(output / "frozen_plan.json", plan)
    score_tables = [region_scores(frame, budget).assign(fold_id=int(fold), partition=phase, Cd_relative_error_budget=budget)
                    for (fold, phase), frame in inputs.groupby(["fold_id", "partition"]) for budget in rc.BUDGETS]
    pd.concat(score_tables, ignore_index=True).to_csv(output / "region_scores.csv", index=False)
    policies, candidates = calibrate_rows(inputs.loc[inputs.partition.eq(PHASE)], controls)
    ra._require(len(policies) == 18 and len(candidates) == 18 * 21, "Incomplete frozen policy/candidate grid")
    candidates.to_csv(output / "calibration_candidates.csv", index=False)
    frozen = {p.name: ra._digest(p) for p in output.iterdir()}
    rc._json(output / "selected_policies.json", {"status": "development_only", "policies": policies,
        "qualified_confidence": False, "frozen_artifact_sha256": frozen})

    # region.load_run accesses audit errors; every policy and score artifact is already on disk.
    rows, _, trace = region.load_run(source, require_source_sha256=CONDITIONAL_SHA256)
    ra._require(trace["summary_sha256"] == plan["source"]["conditional_summary_sha256"], "Conditional source changed during run")
    rows = validate_audit_alignment(rows, inputs, train, record)
    tables = evaluate_audit(rows, policies, controls)
    tables["calibration_candidates"] = candidates
    for name, table in tables.items():
        if name != "calibration_candidates":
            table.to_csv(output / f"{name}.csv", index=False)
    report = {**plan, "status": "complete_development_only", "n_policies": len(policies),
        "n_audit_rows": len(rows), "n_audit_geometries": int(rows.geometry_id.nunique()), "audit_source_trace": trace,
        "table_rows": {name: len(table) for name, table in tables.items()},
        "artifact_sha256": {p.name: ra._digest(p) for p in sorted(output.iterdir())}}
    rc._json(output / "summary.json", report)
    return tables, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("conditional-run", "selective-run", "polars", "split", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    _, report = run_study(**vars(parser.parse_args()))
    print(f"Development only: {report['n_policies']} frozen complete-region policies; no qualified confidence.")


if __name__ == "__main__":
    main()
