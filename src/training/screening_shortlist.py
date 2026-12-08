"""Frozen, cached-label development screening; no inference, fitting or solver work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.training import referral_calibration as rc
from src.training import reliability_analysis as ra

FULL_ROWS, FULL_GEOMETRIES = 538380, 572
AUDIT_ROWS, AUDIT_GEOMETRIES = (93534, 88974, 88913), (96, 96, 95)
SOURCE_SHA256 = "db35561467135a90639bc70cd9b2cd9188b2995df7e66441245f16ec7a54c0b7"
CLOUD_SHA256 = "a48d0ffbf845fd044d1b05884a439e12e4e5b5c0394acd27ad5812cc3886fb7c"
K, B, M = 5, 10, 20
ALPHAS, METHODS = (4, 5, 6), ("S5", "S10", "R10")
JOIN = [*ra.KEYS, "fold_id", "canonical_train_position"]
IDENTITY = [*JOIN, "partition"]
PREDICTED = [f"predicted_{t}" for t in ra.TARGETS]
ACTUAL = [f"actual_{t}" for t in ra.TARGETS]
RISK, EXTRAP = "risk_budget_0.2", "risk_extrapolation_budget_0.2"
FLAGS = ["hard_referral", EXTRAP]
DIAGNOSTICS = ["raw_log_Cd_std", "geometry_distance", RISK]
ALLOWLIST = [*IDENTITY, *PREDICTED, *DIAGNOSTICS, *FLAGS]
LABEL_NOTICE = "Existing cached dataset labels only; not new CFD or airworthiness validation."


def _fingerprints(source):
    paths = sorted(source.rglob("*"))
    ra._require(not any(p.is_symlink() for p in paths), "Source symlinks are not permitted")
    return {p.relative_to(source).as_posix(): ra._digest(p) for p in paths if p.is_file()}


def _read_csv(path, columns):
    return pd.read_csv(path, usecols=columns, float_precision="round_trip", keep_default_na=False,
                       dtype={c: str for c in ["geometry_id", "partition", *FLAGS] if c in columns})


def _identities(rows):
    ra._require(rows.columns.is_unique and set(JOIN).issubset(rows), "Missing/duplicate identity columns")
    ra._require(rows.geometry_id.map(lambda x: isinstance(x, str) and bool(x.strip())).all(),
                "Geometry IDs must be nonempty strings")
    numeric = [*ra.KEYS[1:], "fold_id", "canonical_train_position"]
    ra._finite(rows[numeric].to_numpy(), (len(rows), len(numeric)), "Identity coordinates")
    integer = rows[["fold_id", "canonical_train_position"]].to_numpy()
    ra._require((integer >= 0).all() and (integer == np.floor(integer)).all()
                and rows.fold_id.isin(range(3)).all() and rows.Re.gt(0).all(), "Invalid fold/position/Re")
    ra._require(not rows[ra.KEYS].duplicated().any() and not rows.canonical_train_position.duplicated().any()
                and rows.groupby("geometry_id").fold_id.nunique().le(1).all(), "Duplicate/cross-fold identities")


def _predictions(rows):
    """Reject the whole report on invalid evidence, never silently remove a candidate."""
    ra._require(rows.columns.is_unique and set(ALLOWLIST).issubset(rows), "Missing prediction columns")
    rows = rows[ALLOWLIST].copy()
    _identities(rows)
    ra._require(rows.partition.eq("audit").all(), "Only audit membership is permitted")
    numeric = PREDICTED + DIAGNOSTICS
    ra._finite(rows[numeric].to_numpy(), (len(rows), len(numeric)), "Predictions: whole report aborted on invalid evidence")
    ra._require(rows.predicted_Cd.gt(0).all() and rows[DIAGNOSTICS].ge(0).all().all()
                and rows[RISK].le(1).all(), "Invalid Cd/diagnostics/probability: no rows dropped")
    for name in FLAGS:
        values = rows[name]
        ra._require(values.notna().all() and (values.dtype.kind == "b" or
                    values.map(lambda x: isinstance(x, str) and x in ("True", "False")).all()),
                    f"Invalid strict boolean: {name}")
        rows[name] = values if values.dtype.kind == "b" else values.eq("True")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        rows["predicted_score"] = rows.predicted_Cl / rows.predicted_Cd
    ra._finite(rows.predicted_score.to_numpy(), (len(rows),), "Signed predicted Cl/Cd: no rows dropped")
    return rows


def _load_predictions(source):
    fingerprints = _fingerprints(source)
    report = json.loads((source / "summary.json").read_text())
    ra._require(report.get("status") == "complete_development_only" and report.get("surrogate_fits") == 0
                and report.get("solver_runs") == 0 and report.get("holdouts_scored") is False
                and report.get("qualified_confidence") is False and report.get("production_policy_recommendation") is None
                and report.get("source", {}).get("source_sha256") == SOURCE_SHA256
                and report.get("configuration") == rc.CONFIGURATION, "Invalid completed conditional-risk source")
    ra._require((report.get("n_rows"), report.get("n_geometries"), report.get("n_policies")) ==
                (FULL_ROWS, FULL_GEOMETRIES, 72), "Frozen source cohort mismatch")
    digests = report.get("artifact_sha256", {})
    required = {"audit_rows.csv", "partitions.csv", "partitions.json", "frozen_plan.json",
                "selected_policies.json", "audit_summary.csv", "audit_baseline.csv", "full_row_summary.csv"}
    ra._require(required.issubset(digests) and all(Path(n).name == n and fingerprints.get(n) == h
                for n, h in digests.items()), "Source artifact SHA256 mismatch/missing digest")
    plan = json.loads((source / "frozen_plan.json").read_text())
    ra._require(plan.get("status") == "development_only" and all(report.get(k) == v for k, v in plan.items()
                if k != "status") and all(digests.get(k) == v for k, v in plan["partition_sha256"].items()),
                "Frozen source plan/hash mismatch")
    cloud_path = source / "cloud-validation.json"
    if not cloud_path.exists():
        cloud_path = source.parent / "cloud-validation.json"
    ra._require(cloud_path.is_file() and not cloud_path.is_symlink(), "Missing source cloud receipt")
    cloud_hash = ra._digest(cloud_path)
    cloud = json.loads(cloud_path.read_text())
    ra._require(cloud.get("status") == "execution_completed" and cloud.get("source_sha256") == CLOUD_SHA256
                and cloud.get("surrogate_fits") == 0 and cloud.get("solver_runs") == 0
                and cloud.get("audit_geometry_ids_match_previous_study") is True, "Invalid source cloud receipt")
    rows = _predictions(_read_csv(source / "audit_rows.csv", ALLOWLIST))
    parts = _read_csv(source / "partitions.csv", IDENTITY)
    _identities(parts)
    ra._require(len(parts) == FULL_ROWS and parts.geometry_id.nunique() == FULL_GEOMETRIES
                and np.array_equal(np.sort(parts.canonical_train_position), np.arange(FULL_ROWS))
                and parts.partition.isin(["risk_fit", "threshold_calibration", "audit"]).all(), "Partition cohort mismatch")
    audit = parts.loc[parts.partition.eq("audit"), IDENTITY].sort_values("canonical_train_position").reset_index(drop=True)
    ra._require(rows[IDENTITY].sort_values("canonical_train_position").reset_index(drop=True).equals(audit),
                "Exact audit identities/positions do not match partitions")
    identities = json.loads((source / "partitions.json").read_text())
    ra._require(set(identities) == {"0", "1", "2"}, "Expected exactly three audit folds")
    for fold, (count, n_ids) in enumerate(zip(AUDIT_ROWS, AUDIT_GEOMETRIES)):
        frame, spec = rows.loc[rows.fold_id.eq(fold)], identities[str(fold)]
        item, original = spec["audit"], spec["source_partitions"]
        evaluation = sorted(original["evaluation"]["geometry_ids"])
        original_audit = np.random.default_rng(rc.PARTITION_SEED + fold).permutation(evaluation)[len(evaluation) // 2:]
        ra._require(len(frame) == count == item["n_rows"] and frame.geometry_id.nunique() == n_ids == item["n_geometries"]
                    and len(item["geometry_ids"]) == n_ids and set(frame.geometry_id) == set(item["geometry_ids"])
                    == set(original_audit) and ra._row_hash(frame) == item["row_sha256"]
                    and not (set(frame.geometry_id) & (set(original["fit"]["geometry_ids"]) |
                             set(original["stopping"]["geometry_ids"]))), "Original audit membership/count/row hash mismatch")
    trace = {"conditional_run": str(source), "file_sha256": fingerprints, "cloud_receipt": str(cloud_path),
             "cloud_receipt_sha256": cloud_hash, "conditional_source_sha256": CLOUD_SHA256,
             "audit_fold_identities": {f: spec["audit"] for f, spec in identities.items()},
             "source": report["source"], "inputs": report["inputs"], "implementation_sha256": report["implementation_sha256"]}
    return rows, identities, trace


def _ties(frame, score, boundaries):
    ordered = frame.sort_values([score, "geometry_id"], ascending=[False, True])
    groups = [{"score": float(value), "geometry_ids": sorted(group.geometry_id)}
              for value, group in ordered.groupby(score, sort=False) if len(group) > 1]
    return {"groups": groups, "tied_rows": sum(len(g["geometry_ids"]) for g in groups),
            "boundaries": {str(k): {"score": float(ordered.iloc[k - 1][score]),
                "geometry_ids": sorted(ordered.loc[ordered[score].eq(ordered.iloc[k - 1][score]), "geometry_id"]),
                "crosses_boundary": bool(k < len(ordered) and ordered.iloc[k - 1][score] == ordered.iloc[k][score])}
                for k in boundaries if k <= len(ordered)}}


def freeze_pools(rows, identities):
    """Pure prediction-only selection, also usable with synthetic audit identities."""
    rows = _predictions(rows)
    ledgers, cells, shortlists = [], [], {}
    for fold in range(3):
        expected = set(identities[str(fold)]["audit"]["geometry_ids"])
        ra._require(set(rows.loc[rows.fold_id.eq(fold), "geometry_id"]) == expected, "Audit membership mismatch")
        for alpha in ALPHAS:
            cell_id = f"fold_{fold}_alpha_{alpha}"
            pool = rows.loc[rows.fold_id.eq(fold) & rows.Re.eq(200000) & rows.Ncrit.eq(9) & rows.Alpha.eq(alpha)].copy()
            pool = pool.sort_values(["predicted_score", "geometry_id"], ascending=[False, True])
            pool["predicted_rank"], pool["cell_id"] = np.arange(1, len(pool) + 1), cell_id
            supported = len(pool) >= M
            sets = {method: [] for method in METHODS}
            if supported:
                sets["S5"], sets["S10"] = pool.geometry_id.iloc[:K].tolist(), pool.geometry_id.iloc[:B].tolist()
                extra = pool.iloc[K:M].sort_values([*FLAGS, RISK, "raw_log_Cd_std", "geometry_id"],
                                                  ascending=[False, False, False, False, True])
                sets["R10"] = sets["S5"] + extra.geometry_id.iloc[:B - K].tolist()
            flagged = pool[FLAGS].any(axis=1)
            for method in METHODS:
                pool[f"selected_{method}"] = pool.geometry_id.isin(sets[method])
                pool[f"deferred_review_{method}"] = flagged | ~pool[f"selected_{method}"]
            pool["deferred_review"] = pool.deferred_review_R10
            pool["outside_contender_window"] = pool.predicted_rank.gt(M)
            pool["mandatory_reference_review"], pool["cfd_approved"] = True, False
            status = "supported" if supported else "unsupported_minimum_pool"
            pool["status"] = status
            cells.append({"cell_id": cell_id, "fold_id": fold, "Alpha": alpha, "Re": 200000, "Ncrit": 9,
                "primary_query": alpha == 5, "status": status, "n_available": len(pool),
                "missing_geometry_ids": sorted(expected - set(pool.geometry_id)),
                "pool_geometry_ids": pool.geometry_id.tolist(),
                "canonical_train_positions": pool.canonical_train_position.astype(int).tolist(),
                "predicted_ties": _ties(pool, "predicted_score", (K, B, M))})
            ledgers.append(pool)
            shortlists[cell_id] = sets
    return pd.concat(ledgers, ignore_index=True), cells, shortlists


def evaluate(candidates, cells, shortlists, truth):
    """Reference top-five is the positive class; never change the frozen review sets."""
    _identities(truth)
    ra._finite(truth[ACTUAL].to_numpy(), (len(truth), 3), "Reference coefficients: whole report aborted")
    ra._require(truth.actual_Cd.gt(0).all(), "Reference Cd must be positive; no row removal")
    joined = candidates.merge(truth[JOIN + ACTUAL], on=JOIN, how="left", validate="one_to_one", indicator=True)
    ra._require(joined._merge.eq("both").all(), "Reference identity/position join mismatch")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        joined["reference_score"] = joined.actual_Cl / joined.actual_Cd
    ra._finite(joined.reference_score.to_numpy(), (len(joined),), "Reference signed Cl/Cd")
    evaluations, confirmed = [], []
    for cell in cells:
        pool = joined.loc[joined.cell_id.eq(cell["cell_id"])].sort_values(
            ["reference_score", "geometry_id"], ascending=[False, True])
        for method in METHODS:
            result = {k: cell[k] for k in ("cell_id", "fold_id", "Alpha", "Re", "Ncrit", "primary_query", "status",
                                           "n_available", "missing_geometry_ids", "predicted_ties")}
            result.update(dict.fromkeys(("TP", "FP", "FN", "precision", "recall", "reviews_required", "initial_reference_lookups_not_requested",
                "best_reference_capture", "best_reference_score", "best_reviewed_reference_score", "best_score_regret",
                "oracle_mean_top5", "mean_best5_reviewed_reference_score", "mean_top5_regret", "full_pool_spearman")))
            result.update(method=method, review_geometry_ids=shortlists[cell["cell_id"]][method],
                          baseline_reference_lookups=len(pool), label_notice=LABEL_NOTICE)
            if cell["status"] != "supported":
                evaluations.append(result)
                continue
            reviewed = pool.loc[pool.geometry_id.isin(result["review_geometry_ids"])]
            oracle, recovered = pool.iloc[:K], reviewed.iloc[:K]
            tp = len(set(oracle.geometry_id) & set(reviewed.geometry_id))
            predicted_rank, reference_rank = pool.predicted_score.rank(method="average"), pool.reference_score.rank(method="average")
            rho = predicted_rank.corr(reference_rank) if predicted_rank.nunique() > 1 and reference_rank.nunique() > 1 else None
            best, found = float(pool.reference_score.iloc[0]), float(reviewed.reference_score.iloc[0])
            oracle_mean, recovered_mean = float((oracle.reference_score / K).sum()), float((recovered.reference_score / K).sum())
            result.update(TP=tp, FP=len(reviewed) - tp, FN=K - tp, precision=tp / len(reviewed), recall=tp / K,
                reviews_required=len(reviewed), baseline_reference_lookups=len(pool), initial_reference_lookups_not_requested=len(pool) - len(reviewed),
                best_reference_capture=found == best, best_reference_score=best, best_reviewed_reference_score=found,
                best_score_regret=best - found, oracle_mean_top5=oracle_mean, mean_best5_reviewed_reference_score=recovered_mean,
                mean_top5_regret=oracle_mean - recovered_mean, full_pool_spearman=None if rho is None else float(rho),
                reference_top5_ids=oracle.geometry_id.tolist(), reference_best_ids=sorted(pool.loc[pool.reference_score.eq(best), "geometry_id"]),
                recovered_top5_ids=recovered.geometry_id.tolist(), predicted_ties=cell["predicted_ties"],
                reference_ties=_ties(pool, "reference_score", (K,)), label_notice=LABEL_NOTICE)
            for value in (result["best_score_regret"], result["mean_top5_regret"], oracle_mean, recovered_mean):
                ra._require(np.isfinite(value), "Nonfinite reference regret: whole report aborted")
            evaluations.append(result)
            confirmed.append(recovered.drop(columns="_merge").assign(method=method,
                confirmed_rank=np.arange(1, K + 1), label_notice=LABEL_NOTICE))
    empty = joined.drop(columns="_merge").iloc[:0].assign(method="", confirmed_rank=0, label_notice=LABEL_NOTICE)
    return pd.DataFrame(evaluations), pd.concat(confirmed, ignore_index=True) if confirmed else empty


def run_demo(conditional_run, output_dir):
    source, output = Path(conditional_run).resolve(), Path(output_dir)
    ra._require(not output.exists() and not output.is_symlink() and not output.resolve().is_relative_to(source),
                "Output directory must be fresh and outside the source")
    started = perf_counter()
    rows, identities, trace = _load_predictions(source)
    loaded = perf_counter()
    candidates, cells, shortlists = freeze_pools(rows, identities)
    code_hashes = {Path(p).name: ra._digest(p) for p in (__file__, ra.__file__, rc.__file__)}
    plan = {"status": "frozen_before_reference", "k": K, "B": B, "M": M, "cells": cells,
        "prediction_usecols": ALLOWLIST, "reference_usecols": JOIN + ACTUAL, "source_trace": trace,
        "implementation_sha256": code_hashes, "ranking": "signed predicted_Cl/predicted_Cd DESC, geometry_id ASC",
        "R10": "S5 + five from ranks 6..20: hard DESC, extrapolation DESC, risk DESC, raw spread DESC, ID ASC",
        "review_priority_not_confidence": True, "shortlists": shortlists, "label_notice": LABEL_NOTICE}
    output.mkdir(parents=True, exist_ok=False)
    tables = {"candidates": candidates, "cells": pd.DataFrame(cells),
              "deferred_review": candidates.loc[candidates.deferred_review].copy()}
    rc._json(output / "plan.json", plan)
    rc._json(output / "shortlists.json", shortlists)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, mode="x")
    frozen = {p.name: ra._digest(p) for p in sorted(output.iterdir())}
    rc._json(output / "freeze_receipt.json", {"status": "frozen_before_reference", "artifact_sha256": frozen})
    frozen["freeze_receipt.json"] = ra._digest(output / "freeze_receipt.json")
    ranked = perf_counter()
    # The sole reference read is after every cell, membership and pre-reference hash is persisted.
    ra._require(_fingerprints(source) == trace["file_sha256"] and
                ra._digest(trace["cloud_receipt"]) == trace["cloud_receipt_sha256"], "Source changed before reference reveal")
    truth = _read_csv(source / "audit_rows.csv", JOIN + ACTUAL)
    ra._require(truth[JOIN].sort_values("canonical_train_position").reset_index(drop=True).equals(
                rows[JOIN].sort_values("canonical_train_position").reset_index(drop=True)), "Reference audit identity changed")
    tables["evaluation"], tables["reference_confirmed_shortlist"] = evaluate(candidates, cells, shortlists, truth)
    ra._require(_fingerprints(source) == trace["file_sha256"] and
                ra._digest(trace["cloud_receipt"]) == trace["cloud_receipt_sha256"], "Source changed during evaluation")
    ra._require(all(ra._digest(output / n) == h for n, h in frozen.items()), "Pre-reference freeze was modified")
    evaluated = perf_counter()
    for name in ("evaluation", "reference_confirmed_shortlist"):
        tables[name].to_csv(output / f"{name}.csv", index=False, mode="x")
    report = {"status": "complete_development_only", "qualified_confidence": False,
        "model_fits": 0, "surrogate_fits": 0, "risk_fits": 0, "solver_runs": 0, "inference_calls": 0,
        "holdouts_scored": False, "production_recommendation": None, "production_policy_recommendation": None,
        "source_full_oof_rows": FULL_ROWS, "source_full_oof_geometries": FULL_GEOMETRIES,
        "n_audit_rows": len(rows), "n_audit_geometries": int(rows.geometry_id.nunique()),
        "audit_fold_counts": {str(f): {"n_rows": len(g), "n_geometries": int(g.geometry_id.nunique())}
                              for f, g in rows.groupby("fold_id")},
        "matched_query_rows": len(candidates), "matched_query_distinct_geometries": int(candidates.geometry_id.nunique()),
        "n_cells": len(cells), "n_supported_cells": sum(c["status"] == "supported" for c in cells),
        "n_evaluations": len(tables["evaluation"]), "source_trace": trace, "implementation_sha256": code_hashes,
        "pre_reference_sha256": frozen, "execution_seconds": {"loading": loaded - started,
            "ranking_and_freezing": ranked - loaded, "reference_evaluation": evaluated - ranked},
        "definitions": {"positive": "Deterministic reference top five by signed Cl/Cd DESC, ID ASC",
            "confusion": "TP=reviewed positive; FP=reviewed outside top5; FN=unreviewed top5",
            "ties": "Exact score equality; ID tie-break is not a unique physical optimum; best capture is score-equality aware",
            "spearman": "Pearson correlation of full-pool average tied ranks; undefined if either score is constant",
            "control": "Compare S10 with R10 at ten reviews; S5 differences alone do not attribute benefit to risk priority",
            "deferred_review": "Hard/extrapolation flagged or not selected by R10; per-method deferred flags also retained",
            "missing": "No exact-query row; not an unsuitable geometry or a reference-based pool exclusion",
            "reference_review": "Required engineering/reference review is not CFD approval or airworthiness certification",
            "hashes": "artifact_hashes.json includes summary.json; a hash manifest necessarily excludes its own digest",
            "cost": "N full-pool cached reference lookups versus initial review count; deferred requests are not permanent savings or speedup"},
        "limitations": [LABEL_NOTICE, "Repeated-development audit; no winner chosen across folds, angles or methods.",
            "Risk score is review priority, not calibrated confidence or L/D uncertainty; no acceptance mask is used.",
            "M20 can miss underestimated winners; all candidates, signed negative lift and deferred reviews remain visible.",
            "Cl/Cm are diagnostics; no unstated moment, stall, structural or application constraints.",
            "Saved predictions only; timings are not ML/CFD speedup. No simulation or dataset-novelty claim."],
        "table_rows": {n: len(t) for n, t in tables.items()},
        "artifact_sha256": {p.name: ra._digest(p) for p in sorted(output.iterdir())}}
    rc._json(output / "summary.json", report)
    rc._json(output / "artifact_hashes.json", {p.name: ra._digest(p) for p in sorted(output.iterdir())})
    return tables, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditional-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    tables, _ = run_demo(**vars(parser.parse_args()))
    print(tables["evaluation"].to_string(index=False))
    print(LABEL_NOTICE)


if __name__ == "__main__":
    main()
