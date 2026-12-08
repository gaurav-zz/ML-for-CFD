"""Diagnostic-only sampled-region analysis of frozen conditional-risk audit decisions."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from src.training import referral_calibration as rc
from src.training import reliability_analysis as ra

SOURCE_SHA256 = "db35561467135a90639bc70cd9b2cd9188b2995df7e66441245f16ec7a54c0b7"
METHODS = (*rc.METHODS, "learned_exceedance_risk")
FULL_ROWS, FULL_GEOMETRIES = 538380, 572
AUDIT_ROWS, AUDIT_GEOMETRIES = (93534, 88974, 88913), (96, 96, 95)
POLICY_KEYS = ["fold_id", "method", "Cd_relative_error_budget", "empirical_risk_cap"]
IDENTITY = ["canonical_train_position", *ra.KEYS, "fold_id", "partition"]
BANDS = ("alpha_le_minus10", "alpha_minus10_to_0", "alpha_0_to_10", "alpha_gt_10")
GROUPS = {"region": ["geometry_id", "Re", "Ncrit", "alpha_band"],
          "polar": ["geometry_id", "Re", "Ncrit"], "geometry": ["geometry_id"],
          "condition": ["Re", "Ncrit", "alpha_band"]}


def alpha_bands(alpha):
    values = ra._finite(np.asarray(alpha), (len(alpha),), "Alpha")
    return np.asarray(BANDS)[np.searchsorted([-10., 0., 10.], values, side="left")]


def acceptance_column(policy):
    return (f"accept_{policy['method']}_budget_{policy['Cd_relative_error_budget']:g}"
            f"_cap_{policy['empirical_risk_cap']:g}")


def frozen_boolean(values):
    """Accept actual booleans or exact CSV True/False tokens, never truthy strings/numbers."""
    values = pd.Series(values)
    ra._require(values.notna().all(), "Missing frozen boolean")
    if values.dtype.kind == "b":
        return values.to_numpy(dtype=bool)
    ra._require(values.map(lambda x: isinstance(x, str) and x in ("True", "False")).all(),
                "Invalid frozen boolean; expected True/False")
    return values.eq("True").to_numpy()


def validate_rows(rows, policies):
    budgets = sorted(set(rc.BUDGETS) | {p["Cd_relative_error_budget"] for p in policies})
    numeric = [*ra.KEYS[1:], "canonical_train_position", "fold_id", *rc.METHODS,
               *[f"{kind}_{target}" for kind in ("actual", "predicted") for target in ra.TARGETS],
               *[f"risk_budget_{b:g}" for b in budgets]]
    booleans = ["hard_referral", "combined_outside_calibration_support",
                *[f"risk_extrapolation_budget_{b:g}" for b in budgets],
                *sorted({acceptance_column(p) for p in policies})]
    ra._require(rows.columns.is_unique and set(IDENTITY + numeric + booleans).issubset(rows.columns),
                "Missing/duplicate audit columns")
    rows = rows.copy().reset_index(drop=True)
    ra._finite(rows[numeric].to_numpy(), (len(rows), len(numeric)), "Audit numerics")
    ra._require(len(rows) > 0 and rows.geometry_id.map(lambda x: isinstance(x, str) and bool(x.strip())).all()
                and rows.partition.eq("audit").all(), "Missing geometry IDs or non-audit phase")
    ra._require(not rows[ra.KEYS].duplicated().any() and not rows.canonical_train_position.duplicated().any()
                and rows.groupby("geometry_id").fold_id.nunique().eq(1).all(), "Duplicate/cross-fold identities")
    integer = rows[["canonical_train_position", "fold_id"]].to_numpy()
    ra._require((integer >= 0).all() and (integer == np.floor(integer)).all(), "Invalid position/fold IDs")
    ra._require((rows[["Re", "actual_Cd", "predicted_Cd"]] > 0).all().all(), "Re and Cd must be positive")
    ra._require((rows[list(rc.METHODS)] >= 0).all().all() and rows[rc.METHODS[2]].le(1).all()
                and rows[[f"risk_budget_{b:g}" for b in budgets]].ge(0).all().all()
                and rows[[f"risk_budget_{b:g}" for b in budgets]].le(1).all().all(), "Invalid frozen scores")
    for column in booleans:
        rows[column] = frozen_boolean(rows[column])
    seen = set()
    for p in policies:
        key = tuple(p[k] for k in POLICY_KEYS)
        ra._require(key not in seen and p["method"] in METHODS and p["fold_id"] in set(rows.fold_id)
                    and p["Cd_relative_error_budget"] in rc.BUDGETS and p["empirical_risk_cap"] in rc.RISK_CAPS,
                    "Invalid/duplicate frozen policy")
        seen.add(key)
        accepted = rows.loc[rows.fold_id.eq(p["fold_id"]), acceptance_column(p)]
        hard = rows.loc[accepted.index, "hard_referral"]
        ra._require(not (accepted & hard).any(), "Frozen acceptance violates hard referral")
        if p.get("status") == "no_eligible_threshold":
            ra._require(not accepted.any(), "Unavailable policy must refer all")
    rows["alpha_band"] = alpha_bands(rows.Alpha.to_numpy())
    _, rows["relative_error"] = ra.error_metrics(rows[[f"actual_{t}" for t in ra.TARGETS]].to_numpy(),
        rows[[f"predicted_{t}" for t in ra.TARGETS]].to_numpy(), np.ones(len(rows), bool))
    return rows


def load_run(conditional_run, *, require_source_sha256=None):
    """Authenticate saved artifacts and audit identities; never load models or canonical holdouts."""
    source = Path(conditional_run)
    report = json.loads((source / "summary.json").read_text())
    ra._require(report.get("status") == "complete_development_only" and report.get("surrogate_fits") == 0
                and report.get("solver_runs") == 0 and report.get("holdouts_scored") is False
                and report.get("qualified_confidence") is False and report.get("production_policy_recommendation") is None
                and report.get("source", {}).get("source_sha256") == SOURCE_SHA256,
                "Invalid completed development source/phase/hash")
    ra._require((report.get("n_rows"), report.get("n_geometries"), report.get("n_policies")) == (FULL_ROWS, FULL_GEOMETRIES, 72),
                "Frozen full OOF population/policy count mismatch")
    digests = report.get("artifact_sha256", {})
    required = {"audit_rows.csv", "audit_summary.csv", "partitions.csv", "partitions.json",
                "selected_policies.json", "frozen_plan.json", "full_row_summary.csv", "audit_baseline.csv"}
    ra._require(required.issubset(digests), "Missing source artifact digests")
    for name, digest in digests.items():
        path = source / name
        ra._require(Path(name).name == name and path.is_file() and not path.is_symlink()
                    and ra._digest(path) == digest, f"Source artifact SHA256 mismatch: {name}")
    plan = json.loads((source / "frozen_plan.json").read_text())
    selected = json.loads((source / "selected_policies.json").read_text())
    ra._require(plan.get("status") == selected.get("status") == "development_only"
                and all(report.get(k) == v for k, v in plan.items() if k != "status"), "Frozen plan mismatch")
    for hashes in (plan["partition_sha256"], selected["frozen_artifact_sha256"]):
        ra._require(all(digests.get(k) == v for k, v in hashes.items()), "Frozen artifact reference mismatch")
    policies = selected["policies"]
    expected = {(f, m, b, c) for f in range(3) for m in METHODS for b in rc.BUDGETS for c in rc.RISK_CAPS}
    ra._require(len(policies) == 72 and {tuple(p[k] for k in POLICY_KEYS) for p in policies} == expected,
                "Expected all 72 frozen policies")
    ra._require(all(p.get("status") in ("selected", "no_eligible_threshold") and
                    ((p.get("threshold") is None) == (p["status"] == "no_eligible_threshold")) and
                    (p.get("threshold") is None or (isinstance(p["threshold"], (int, float)) and
                     np.isfinite(p["threshold"]) and p["threshold"] >= 0)) for p in policies),
                "Invalid frozen policy status/threshold")
    flags = {acceptance_column(p) for p in policies} | {"hard_referral", "combined_outside_calibration_support"}
    flags.update(f"risk_extrapolation_budget_{b:g}" for b in rc.BUDGETS)
    rows = pd.read_csv(source / "audit_rows.csv", dtype={"geometry_id": str, **dict.fromkeys(flags, str)},
                       float_precision="round_trip")
    ra._require({c for c in rows if c.startswith("accept_")} == {acceptance_column(p) for p in policies},
                "Frozen acceptance columns mismatch")
    rows = validate_rows(rows, policies)
    parts = pd.read_csv(source / "partitions.csv", usecols=IDENTITY, dtype={"geometry_id": str},
                        float_precision="round_trip")
    ra._require(len(parts) == FULL_ROWS and parts.geometry_id.nunique() == FULL_GEOMETRIES
                and np.array_equal(np.sort(parts.canonical_train_position), np.arange(FULL_ROWS)),
                "Frozen partition population mismatch")
    audit = parts.loc[parts.partition.eq("audit")].sort_values("canonical_train_position").reset_index(drop=True)
    aligned = rows[IDENTITY].sort_values("canonical_train_position").reset_index(drop=True)
    ra._require(aligned.equals(audit), "Audit identity fields do not align with frozen partitions")
    identities = json.loads((source / "partitions.json").read_text())
    summaries = {tuple(p[k] for k in POLICY_KEYS): p for p in report["audit_summary"]}
    ra._require(len(report["audit_summary"]) == len(summaries) == 72, "Audit summary policy count mismatch")
    fold_hashes = {}
    for fold, (count, geometries) in enumerate(zip(AUDIT_ROWS, AUDIT_GEOMETRIES)):
        frame, identity = rows.loc[rows.fold_id.eq(fold)], identities[str(fold)]["audit"]
        digest = ra._row_hash(frame)
        ra._require(len(frame) == count == identity["n_rows"] and frame.geometry_id.nunique() == geometries
                    == identity["n_geometries"] and set(frame.geometry_id) == set(identity["geometry_ids"])
                    and digest == identity["row_sha256"], "Frozen audit fold count/hash mismatch")
        fold_hashes[str(fold)] = digest
    for p in policies:
        prior = summaries.get(tuple(p[k] for k in POLICY_KEYS), {})
        ra._require(all(prior.get(k) == v for k, v in p.items()) and prior.get("row_sha256") == fold_hashes[str(p["fold_id"])],
                    "Policy/audit summary or fold hash mismatch")
    cloud_path, cloud = source.parent / "cloud-validation.json", None
    if cloud_path.is_file():
        cloud = json.loads(cloud_path.read_text())
        ra._require(cloud.get("status") == "execution_completed" and cloud.get("surrogate_fits") == 0
                    and cloud.get("solver_runs") == 0, "Invalid source cloud validation")
    if require_source_sha256 is not None:
        ra._require(cloud is not None and cloud.get("source_sha256") == require_source_sha256,
                    "Required conditional source SHA256 mismatch/missing cloud validation")
    trace = {"conditional_run": str(source), "summary_sha256": ra._digest(source / "summary.json"),
             "artifact_sha256": digests, "source": report["source"], "inputs": report["inputs"],
             "implementation_sha256": report["implementation_sha256"], "fold_row_sha256": fold_hashes,
             "cloud_validation": cloud, "cloud_validation_sha256": ra._digest(cloud_path) if cloud else None}
    return rows, policies, trace


def group_metrics(frame, keys, accepted, budget):
    """One narrow aggregation; whole-sample errors remain visible for partially retained groups."""
    work = frame[[*dict.fromkeys([*keys, "geometry_id", "Alpha", "canonical_train_position"])]].copy()
    work["relative"], work["accepted"] = frame.relative_error.to_numpy(), accepted
    work["unsafe"] = work.relative.gt(budget)
    work["accepted_unsafe"] = work.unsafe & work.accepted
    work["retained_relative"] = work.relative.where(work.accepted)
    work["hard"] = frame.hard_referral.to_numpy()
    work["outside"] = frame.combined_outside_calibration_support.to_numpy()
    work["extrapolation"] = frame[f"risk_extrapolation_budget_{budget:g}"].to_numpy()
    grouped = work.groupby(keys, sort=True, observed=True, dropna=False)
    result = grouped.agg(n_rows=("accepted", "size"), n_geometries=("geometry_id", "nunique"),
        retained_rows=("accepted", "sum"), over_budget_rows=("unsafe", "sum"),
        retained_over_budget_rows=("accepted_unsafe", "sum"), max_relative_error=("relative", "max"),
        retained_max_relative_error=("retained_relative", "max"), alpha_min=("Alpha", "min"),
        alpha_max=("Alpha", "max"), first_canonical_train_position=("canonical_train_position", "min"),
        hard_referral_rows=("hard", "sum"), combined_outside_rows=("outside", "sum"),
        risk_extrapolation_rows=("extrapolation", "sum")).reset_index()
    result["row_coverage"] = result.retained_rows / result.n_rows
    result["over_budget_fraction"] = result.over_budget_rows / result.n_rows
    result["retained_over_budget_fraction"] = result.retained_over_budget_rows / result.retained_rows.replace(0, np.nan)
    result["FN"], result["TP"] = result.retained_over_budget_rows, result.over_budget_rows - result.retained_over_budget_rows
    result["TN"] = result.retained_rows - result.FN
    result["FP"] = result.n_rows - result.retained_rows - result.TP
    for name, numerator, denominator in (("conditional_risk", result.FN, result.retained_rows),
            ("FPR", result.FP, result.FP + result.TN), ("missed_referral_rate", result.FN, result.FN + result.TP),
            ("unnecessary_fraction_among_referrals", result.FP, result.FP + result.TP)):
        result[name] = numerator / denominator.replace(0, np.nan)
    result["retention"] = np.select([result.retained_rows.eq(0), result.retained_rows.eq(result.n_rows)],
                                    ["fully_referred", "fully_retained"], default="partially_retained")
    return result


def group_summary(table):
    accepted = table.retained_rows.gt(0)
    result = {"n_groups": len(table), "min_row_coverage": float(table.row_coverage.min())}
    for state in ("fully_retained", "partially_retained", "fully_referred"):
        mask = table.retention.eq(state)
        result[f"{state}_groups"] = int(mask.sum())
        result[f"{state}_groups_with_over_budget_points"] = int((mask & table.over_budget_rows.gt(0)).sum())
        result[f"{state}_groups_with_retained_over_budget_points"] = int((mask & table.retained_over_budget_rows.gt(0)).sum())
    for column in ("max_relative_error", "retained_max_relative_error", "over_budget_fraction",
                   "retained_over_budget_fraction", "row_coverage", "n_rows", "retained_rows"):
        values = table.loc[accepted, column]
        for label, quantile in (("min", 0), ("p50", .5), ("p95", .95), ("max", 1)):
            result[f"accepted_group_{column}_{label}"] = float(values.quantile(quantile)) if len(values) else None
    return result


def analyze_rows(rows, policies, *, emit=None):
    """Pure synthetic-friendly API; emit(name, frame) streams tables instead of retaining them."""
    rows = validate_rows(rows, policies)
    tables, points, regions, support = {}, [], [], []

    def save(name, table, key):
        table = table.assign(**key)
        if emit is None:
            tables.setdefault(name, []).append(table)
        else:
            emit(name, table)

    for fold, frame in rows.groupby("fold_id", sort=True):
        actual = frame[[f"actual_{t}" for t in ra.TARGETS]].to_numpy()
        predicted = frame[[f"predicted_{t}" for t in ra.TARGETS]].to_numpy()
        ids, all_rows = frame.geometry_id.to_numpy(), np.ones(len(frame), bool)
        baselines = {}
        common = {"fold_id": int(fold), "row_sha256": ra._row_hash(frame)}
        for budget in rc.BUDGETS:
            baselines[budget] = rc.diagnostics(actual, predicted, ids, all_rows, budget)
            key = {**common, "Cd_relative_error_budget": budget}
            save("point_baseline", pd.DataFrame([baselines[budget]]), key)
            for name, keys in GROUPS.items():
                save(f"{name}_baseline", group_metrics(frame, keys, all_rows, budget), key)
        for policy in (p for p in policies if p["fold_id"] == fold):
            budget = policy["Cd_relative_error_budget"]
            accepted = frame[acceptance_column(policy)].to_numpy()
            key = {**common, **{k: policy[k] for k in POLICY_KEYS}, "policy_status": policy.get("status", "frozen")}
            points.append({**key, **rc.diagnostics(actual, predicted, ids, accepted, budget),
                           **{f"baseline_{k}": v for k, v in baselines[budget].items()}})
            summary = {**key, "baseline_reference_points": len(frame), "referred_reference_points": int((~accepted).sum())}
            for name, keys in GROUPS.items():
                table = group_metrics(frame, keys, accepted, budget)
                save("condition_summary" if name == "condition" else f"{name}_metrics", table, key)
                if name != "condition":
                    summary.update({f"{name}_{k}": v for k, v in group_summary(table).items()})
                    save("failures_diagnostic", table.loc[table.over_budget_rows.gt(0)].reindex(
                        columns=[*GROUPS["region"], *[c for c in table if c not in GROUPS["region"]]]),
                        {**key, "grouping": name})
                if name == "polar":
                    summary.update(baseline_polar_reference_requests=len(table),
                        polar_reference_requests_with_any_referral=int(table.retention.ne("fully_retained").sum()))
            regions.append(summary)
            for flag in ("hard_referral", "combined_outside_calibration_support", f"risk_extrapolation_budget_{budget:g}"):
                for value in (False, True):
                    mask = frame[flag].eq(value).to_numpy()
                    support.append({**key, "support_flag": flag, "outside_or_flagged": value,
                        **rc.diagnostics(actual[mask], predicted[mask], ids[mask], accepted[mask], budget),
                        **{f"baseline_{k}": v for k, v in rc.diagnostics(actual[mask], predicted[mask], ids[mask], all_rows[mask], budget).items()}})
    compact = {"point_summary": pd.DataFrame(points), "region_summary": pd.DataFrame(regions),
               "support_summary": pd.DataFrame(support)}
    return {**{name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}, **compact}


def run_analysis(conditional_run, output_dir, *, require_source_sha256=None):
    output = Path(output_dir)
    ra._require(not output.exists() and not output.is_symlink(), "Output directory must be fresh (nonexistent)")
    rows, policies, trace = load_run(conditional_run, require_source_sha256=require_source_sha256)
    output.mkdir(parents=True, exist_ok=False)
    counts = {}

    def emit(name, table):
        table.to_csv(output / f"{name}.csv", mode="a" if name in counts else "x", header=name not in counts,
                     index=False, chunksize=20_000)
        counts[name] = counts.get(name, 0) + len(table)

    tables = analyze_rows(rows, policies, emit=emit)
    for name, table in tables.items():
        emit(name, table)
    report = {"schema_version": 1, "status": "complete_diagnostic_only", "diagnostic_only": True,
        "qualified_confidence": False, "production_policy_recommendation": None, "region_policy_implemented": False,
        "surrogate_fits": 0, "risk_fits": 0, "solver_runs": 0, "holdouts_scored": False,
        "n_policies": len(policies), "n_audit_rows": len(rows), "n_audit_geometries": int(rows.geometry_id.nunique()),
        "source_full_oof_rows": FULL_ROWS, "source_full_oof_geometries": FULL_GEOMETRIES, "source_trace": trace,
        "audit_fold_counts": {str(f): {"n_rows": len(g), "n_geometries": int(g.geometry_id.nunique())}
                              for f, g in rows.groupby("fold_id")},
        "implementation_sha256": {Path(p).name: ra._digest(p) for p in (__file__, rc.__file__, ra.__file__)},
        "software_versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "definitions": {"alpha_bands": dict(zip(BANDS, ("(-inf,-10]", "(-10,0]", "(0,10]", "(10,inf)"))),
            "group_keys": GROUPS, "positive": "abs(predicted_Cd-actual_Cd)/actual_Cd > budget; no clamp",
            "accepted_group": "At least one sampled point retained; not a new group-level acceptance policy.",
            "max_relative_error": "All sampled points in group, including referred points.",
            "retained_max_relative_error": "Only frozen accepted points; undefined when none retained.",
            "baseline": "Every audit row, including hard referrals; per fold/budget, independent of policies.",
            "confusion": "TP=over-budget referred; FN=over-budget retained; FP=within-budget referred; TN=within-budget retained.",
            "group_distributions": "Equal-weight groups with at least one retained point; linear min/p50/p95/max quantiles.",
            "undefined_denominators": "JSON null / CSV empty; never zero-filled",
            "cost_proxy": "One reference request per (geometry_id,Re,Ncrit) with any referred point; counts only.",
            "failures_diagnostic": "Every sampled group with over-budget points, including fully referred; no ranking.",
            "csv_trace": "All CSVs share source_trace; fold hashes and natural group keys identify sampled source rows."},
        "limitations": ["Previously inspected development audit only; no canonical holdouts or blind validation.",
            "Fixed alpha bands are descriptive, not stall labels; no interpolation or periodic-angle equivalence assumed.",
            "Fully retained means all AVAILABLE sampled points, not bounds over continuous alpha or unobserved conditions.",
            "Accepted-group whole-sample errors include referred points; retained errors alone can hide regional risk.",
            "No reranking, recalibration, fitting, winner selection, new referral policy or confidence qualification.",
            "Support flags remain descriptive; groups are never subdivided into falsely complete supported subsets.",
            "Reference counts are not solver timings, speedup, convergence estimates or a performance claim."],
        "table_rows": counts, "artifact_sha256": {p.name: ra._digest(p) for p in sorted(output.iterdir())}}
    rc._json(output / "summary.json", report)
    return tables, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditional-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--require-source-sha256", help="Require sibling cloud-validation.json conditional source bundle SHA256")
    _, report = run_analysis(**vars(parser.parse_args()))
    print(f"Diagnostic only: {report['n_policies']} frozen policies; {report['n_audit_rows']} audit rows; "
          f"{report['n_audit_geometries']} audit geometries. No region policy or continuous-region guarantee.")


if __name__ == "__main__":
    main()
