"""Research-only joint-error diagnosis and gate audit on frozen aerodynamic predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier

from src.training import conditional_risk as cr
from src.training import reliability_analysis as ra
from src.training import screening_budgets as budgets

FEATURE_NAMES = (*cr.FEATURE_NAMES, "member_Cl_std", "member_Cm_std")
METHODS = ("raw_log_Cd_std", "joint_learned_risk")


def build_features(frame, geometry, predicted, raw_cd, support, member_spreads, *, hard):
    """Only named prediction-time inputs; IDs align rows but do not become features."""
    hard = np.asarray(hard)
    predicted, raw_cd, member_spreads = map(np.asarray, (predicted, raw_cd, member_spreads))
    ra._require(hard.shape == (len(frame),) and hard.dtype.kind == "b" and predicted.shape == (len(frame), 3) and
                 raw_cd.shape == (len(frame),) and member_spreads.shape == (len(frame), 2) and len(support) == len(frame),
                 "Invalid numerical hard mask or feature inputs")
    result = pd.DataFrame(np.zeros((len(frame), len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    usable = np.flatnonzero(~hard)
    if len(usable):
        requested = frame.iloc[usable]
        matching = geometry.loc[geometry.geometry_id.isin(requested.geometry_id)]
        base = cr.build_features(requested, matching, predicted[usable], raw_cd[usable], support.iloc[usable])
        spread = ra._finite(member_spreads[usable], (len(usable), 2), "Cl/Cm raw member spreads")
        ra._require((spread >= 0).all(), "Negative member disagreement")
        result.iloc[usable, :len(cr.FEATURE_NAMES)] = base.to_numpy()
        result.iloc[usable, len(cr.FEATURE_NAMES):] = spread
    # Hard rows keep deterministic, label-independent placeholders and must remain referred.
    ra._require(tuple(result.columns) == FEATURE_NAMES, "Joint risk feature order mismatch")
    return result


def outcomes(predicted, reference, hard, profile):
    """Unknown truth never becomes a safe label or a runtime hard-referral feature."""
    predicted, reference, hard = np.asarray(predicted), np.asarray(reference), np.asarray(hard)
    ra._require(predicted.shape == reference.shape and predicted.ndim == 2 and predicted.shape[1] == 3 and
                 predicted.dtype.kind in "iuf" and reference.dtype.kind in "iuf" and
                 hard.shape == (len(reference),) and hard.dtype.kind == "b", "Invalid outcome arrays")
    known = np.isfinite(reference).all(axis=1) & (reference[:, 1] > 0)
    passed = np.zeros((len(reference), 3), bool)
    normalized = np.full((len(reference), 3), np.inf)
    if known.any():
        assessed = budgets.evaluate(predicted[known], reference[known], profile)
        passed[known], normalized[known] = assessed["coefficient_pass"], assessed["normalized_errors"]
    passed[hard], normalized[hard] = False, np.inf
    return {"reference_known": known, "coefficient_pass": passed,
            "joint_failed": ~passed.all(axis=1), "normalized_errors": normalized}


def _features(frame):
    ra._require(isinstance(frame, pd.DataFrame) and tuple(frame.columns) == FEATURE_NAMES, "Fixed joint feature schema required")
    values = frame.to_numpy()
    ra._require(values.shape == (len(frame), len(FEATURE_NAMES)) and values.dtype.kind in "iuf", "Real numeric joint features required")
    return values.astype(float)


def fit_risk(features, failed, hard, label_known, geometry_ids, fold, protocol):
    """Fit one fixed diagnostic classifier; no surrogate fitting or random row split."""
    x = _features(features)
    failed, hard, known, ids = map(np.asarray, (failed, hard, label_known, geometry_ids))
    ra._require(all(v.shape == (len(x),) for v in (failed, hard, known, ids)) and
                 all(v.dtype.kind == "b" for v in (failed, hard, known)) and
                 not pd.isna(ids).any() and type(fold) is int and fold in range(3), "Invalid risk-fit masks/geometry IDs")
    eligible = ~hard & known
    ra._finite(x[eligible], (int(eligible.sum()), len(FEATURE_NAMES)), "Eligible joint risk-fit features")
    y = failed[eligible].astype(int)
    counts = np.bincount(y, minlength=2).tolist()
    params = {k: protocol["risk_model"][k] for k in cr.MODEL_PARAMS}
    params["random_state"] = protocol["risk_model"]["random_states"][fold]
    model, constant = None, float(y[0]) if len(y) else 1.
    weights = np.empty(0)
    if len(y):
        groups, unique = pd.factorize(ids[eligible], sort=True)
        group_counts = np.bincount(groups)
        weights = len(y)/(len(unique)*group_counts[groups])
        ra._require(np.isfinite(weights).all() and (weights > 0).all() and np.isclose(weights.mean(), 1.), "Invalid geometry weights")
        if all(counts):
            model = HistGradientBoostingClassifier(**params)
            model.fit(x[eligible], y, sample_weight=weights)
            constant = None
    metadata = {"fold_id": fold, "status": "fitted" if model is not None else ("constant_single_class" if len(y) else "no_known_eligible_labels"),
        "classifier_fitted": model is not None, "fit_rows": int(eligible.sum()),
        "fit_geometries": len(np.unique(ids[eligible])), "unknown_reference_rows": int((~known).sum()),
        "excluded_numerical_rows": int(hard.sum()), "class_counts": counts, "parameters": params,
        "feature_names": list(FEATURE_NAMES), "weighting": protocol["risk_model"]["weighting"],
        "budget_profile_sha256": protocol["budget_profile_sha256"], "dimensional_load_context": None,
        "mean_sample_weight": float(weights.mean()) if len(weights) else None,
        "qualified_confidence": False, "automatic_solver_approved": False}
    return {"model": model, "constant": constant, "metadata": metadata,
            "feature_min": x[eligible].min(axis=0) if eligible.any() else None,
            "feature_max": x[eligible].max(axis=0) if eligible.any() else None}


def score(bundle, features, budget_profile_sha256):
    """Uncalibrated class-1 score and input-only extrapolation mask."""
    ra._require(bundle["metadata"]["budget_profile_sha256"] == budget_profile_sha256,
                 "Risk scores require the original frozen target budget")
    x = _features(features)
    model = bundle["model"]
    valid = np.isfinite(x).all(axis=1)
    values = np.ones(len(x), dtype=float)
    if model is None:
        values[valid] = bundle["constant"]
    elif valid.any():
        classes = np.asarray(model.classes_)
        ra._require(set(classes) == {0, 1} and classes.shape == (2,), "Unexpected joint classifier classes")
        probabilities = ra._finite(model.predict_proba(x[valid]), (int(valid.sum()), 2), "Joint risk scores")
        values[valid] = probabilities[:, np.flatnonzero(classes == 1)[0]]
    ra._require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), "Invalid uncalibrated risk scores")
    outside = np.ones(len(x), bool)
    if bundle["feature_min"] is not None:
        outside[valid] = ((x[valid] < bundle["feature_min"]) | (x[valid] > bundle["feature_max"])).any(axis=1)
    return values, outside


def geometry_lower_bound(successes, total, confidence=.95):
    """Pointwise fixed-policy source-label bound under stated IID geometry assumptions."""
    ra._require(type(successes) is type(total) is int and 0 <= successes <= total and
                 isinstance(confidence, (int, float)) and not isinstance(confidence, bool) and
                 np.isfinite(confidence) and 0 < confidence < 1, "Invalid geometry binomial counts/confidence")
    if total == 0:
        return None
    if successes == 0:
        return 0.
    return float(beta.ppf(1-confidence, successes, total-successes+1))


def metrics(failed, geometry_ids, accepted):
    failed, ids, accepted = map(np.asarray, (failed, geometry_ids, accepted))
    ra._require(failed.shape == ids.shape == accepted.shape and failed.ndim == 1 and
                 failed.dtype.kind == accepted.dtype.kind == "b" and not pd.isna(ids).any(), "Invalid gate metric arrays")
    groups, unique = pd.factorize(ids, sort=True)
    count = np.bincount(groups[accepted], minlength=len(unique))
    bad = np.bincount(groups[accepted & failed], minlength=len(unique))
    supported = count > 0
    n_rows, n_geometries = int(accepted.sum()), int(supported.sum())
    n_bad_rows, n_bad_geometries = int((accepted & failed).sum()), int((bad[supported] > 0).sum())
    safe = n_geometries-n_bad_geometries
    return {"n_rows": len(ids), "n_geometries": len(unique), "retained_rows": n_rows,
        "retained_geometries": n_geometries, "referred_rows": int((~accepted).sum()),
        "row_coverage": n_rows/len(ids) if len(ids) else None,
        "geometry_coverage": n_geometries/len(unique) if len(unique) else None,
        "unsafe_retained_rows": n_bad_rows, "unsafe_retained_geometries": n_bad_geometries,
        "retained_row_joint_failure_fraction": n_bad_rows/n_rows if n_rows else None,
        "retained_geometry_any_failure_fraction": n_bad_geometries/n_geometries if n_geometries else None,
        "safe_retained_geometries": safe, "geometry_success_lower_bound_95_iid_assumption": geometry_lower_bound(safe, n_geometries),
        "TP_referred_unsafe": int((~accepted & failed).sum()), "TN_retained_safe": int((accepted & ~failed).sum()),
        "FP_referred_safe": int((~accepted & ~failed).sum()), "FN_retained_unsafe": n_bad_rows,
        "qualified_confidence": False}


def _hard_inputs(values, hard, outside):
    values, hard, outside = map(np.asarray, (values, hard, outside))
    ra._require(values.ndim == 1 and values.dtype.kind in "iuf" and hard.shape == outside.shape == values.shape and
                 hard.dtype.kind == outside.dtype.kind == "b", "Explicit numerical and range-referral masks required")
    return hard | outside | ~np.isfinite(values) | (values < 0)


def select_threshold(values, hard, failed, geometry_ids, protocol, *, outside):
    """Search only calibration scores/labels; empirical constraints are not certificates."""
    values, hard, failed, ids = map(np.asarray, (values, hard, failed, geometry_ids))
    hard = _hard_inputs(values, hard, outside)
    ra._require(values.ndim == 1 and hard.shape == failed.shape == ids.shape == values.shape and
                 hard.dtype.kind == failed.dtype.kind == "b" and not pd.isna(ids).any(), "Invalid threshold calibration arrays")
    spec = protocol["calibration"]
    candidates = []
    if (~hard).any():
        quantiles = spec["quantiles"]
        thresholds = np.quantile(values[~hard], quantiles, method="lower")
        for quantile, threshold in zip(quantiles, thresholds):
            accepted = (values <= threshold) & ~hard
            measured = metrics(failed, ids, accepted)
            eligible = (measured["retained_geometries"] >= spec["minimum_accepted_geometries"] and
                measured["retained_rows"] > 0 and measured["retained_row_joint_failure_fraction"] <= spec["maximum_accepted_row_joint_failure_fraction"] and
                measured["retained_geometry_any_failure_fraction"] <= spec["maximum_accepted_geometry_any_failure_fraction"])
            candidates.append({"quantile": float(quantile), "threshold": float(threshold), **measured, "eligible": bool(eligible)})
    eligible = [r for r in candidates if r["eligible"]]
    chosen = min(eligible, key=lambda r: (-r["retained_rows"], r["threshold"], r["quantile"])) if eligible else None
    for row in candidates:
        row["selected"] = row is chosen
    n = len(np.unique(ids))
    policy = {"status": "empirical_selected_unqualified" if chosen else "no_eligible_research_threshold",
        "threshold": chosen["threshold"] if chosen else None, "quantile": chosen["quantile"] if chosen else None,
        "calibration": chosen, "calibration_total_geometries": n,
        "maximum_all_pass_fixed_policy_calibration_lower_bound": geometry_lower_bound(n, n),
        "searched_calibration_bound_is_not_a_certificate": True,
        "strict_policy_status": "refer_all_unqualified", "qualified_confidence": False,
        "budget_profile_sha256": protocol["budget_profile_sha256"], "dimensional_load_context": None,
        "production_adoption_approved": False, "automatic_solver_approved": False}
    return policy, candidates


def apply_policy(policy, values, hard, budget_profile_sha256, *, outside, conditions=None):
    """No references or errors accepted by this prediction-time rule."""
    ra._require(policy["budget_profile_sha256"] == budget_profile_sha256,
                 "Gate decisions require the original frozen target budget")
    values, hard = np.asarray(values), np.asarray(hard)
    hard = _hard_inputs(values, hard, outside)
    scope = np.ones(len(values), bool)
    if "condition" in policy:
        condition = policy["condition"]
        ra._require(isinstance(condition, dict) and set(condition) == {"Alpha", "Re", "Ncrit"} and
                     isinstance(conditions, pd.DataFrame) and len(conditions) == len(values) and
                     conditions.columns.is_unique and set(condition).issubset(conditions.columns),
                     "Condition-bound gate requires explicit aligned source conditions")
        scope = conditions[list(condition)].eq(pd.Series(condition)).fillna(False).all(axis=1).to_numpy(dtype=bool)
    threshold = policy["threshold"]
    if threshold is None:
        return np.zeros(len(values), bool)
    ra._require(np.isfinite(threshold) and threshold >= 0, "Invalid frozen gate threshold")
    return (values <= threshold) & ~hard & scope


def diagnosis(frame, predicted, reference, hard, profile):
    """Post-freeze coefficient/region breakdown; never feeds current gate selection."""
    observed = outcomes(predicted, reference, hard, profile)
    passed = observed["coefficient_pass"]
    work = frame[[*ra.KEYS]].copy()
    work["joint_failed"] = observed["joint_failed"]
    work["reference_known"] = observed["reference_known"]
    for i, target in enumerate(ra.TARGETS):
        work[f"failed_{target}"] = ~passed[:, i]
        work[f"normalized_{target}"] = observed["normalized_errors"][:, i]
    pattern = np.full(len(work), "none", dtype=object)
    for code in range(1, 8):
        flags = [bool(code & (1 << i)) for i in range(3)]
        selected = np.all((~passed) == np.asarray(flags), axis=1)
        pattern[selected] = "+".join(t for t, flag in zip(ra.TARGETS, flags) if flag)
    numerical = np.asarray(hard) | ~np.isfinite(predicted).all(axis=1) | (np.asarray(predicted)[:, 1] <= 0)
    pattern[numerical], pattern[~observed["reference_known"]] = "numerical_referral", "reference_unknown"
    work["failure_pattern"] = pattern
    work["alpha_band"] = np.asarray(("alpha_le_minus10", "alpha_minus10_to_0", "alpha_0_to_10", "alpha_gt_10"))[
        np.searchsorted([-10., 0., 10.], work.Alpha.to_numpy(), side="left")]
    work["Re_band"] = np.asarray(("Re_le_100k", "Re_100k_to_300k", "Re_300k_to_1M", "Re_gt_1M"))[
        np.searchsorted([100000., 300000., 1000000.], work.Re.to_numpy(), side="left")]
    combinations = work.groupby("failure_pattern", sort=True).agg(n_rows=("geometry_id", "size"), n_geometries=("geometry_id", "nunique")).reset_index()
    combinations["row_fraction"] = combinations.n_rows/len(work)
    regions = work.groupby(["alpha_band", "Re_band", "Ncrit"], sort=True, observed=True).agg(
        n_rows=("joint_failed", "size"), n_geometries=("geometry_id", "nunique"), joint_failure_fraction=("joint_failed", "mean"),
        Cl_failure_fraction=("failed_Cl", "mean"), Cd_failure_fraction=("failed_Cd", "mean"), Cm_failure_fraction=("failed_Cm", "mean")).reset_index()
    residual = np.asarray(predicted)[:, 2]-np.asarray(reference)[:, 2]
    work["Cm_signed_residual"] = np.where(observed["reference_known"] & np.isfinite(residual), residual, np.nan)
    work["Cm_absolute_residual"] = np.abs(work.Cm_signed_residual)
    geometries = work.groupby("geometry_id", sort=True).agg(n_rows=("joint_failed", "size"),
        joint_failure_fraction=("joint_failed", "mean"), Cm_failure_fraction=("failed_Cm", "mean"),
        Cm_mean_signed_residual=("Cm_signed_residual", "mean"), Cm_median_absolute_residual=("Cm_absolute_residual", "median"),
        Cm_residual_std=("Cm_signed_residual", "std"), Cm_valid_residual_rows=("Cm_signed_residual", "count")).reset_index()
    return work, combinations, regions, geometries
