"""Versioned research error budgets; observed passes are not prediction confidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TARGETS = ("Cl", "Cd", "Cm")
LOAD_CAPS = ("max_lift_error_N_per_m", "max_drag_error_N_per_m", "max_moment_error_N_m_per_m")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _scalar(value, name):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"Numeric {name} required")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"Unrepresentable {name}") from error
    _require(np.isfinite(number), f"Finite {name} required")
    return number


def read_profile(path):
    contents = Path(path).read_bytes()
    profile = json.loads(contents)
    _require(isinstance(profile, dict) and type(profile.get("schema_version")) is int and
             profile["schema_version"] == 1 and isinstance(profile.get("profile_id"), str) and profile["profile_id"].strip(),
             "Versioned budget profile required")
    coefficients(profile)
    return profile, hashlib.sha256(contents).hexdigest()


def coefficients(profile):
    _require(isinstance(profile, dict) and isinstance(profile.get("budgets"), dict) and
             set(profile["budgets"]) == set(TARGETS), "Cl/Cd/Cm budgets required")
    values = []
    for name in TARGETS:
        budget = profile["budgets"][name]
        _require(isinstance(budget, dict) and set(budget) == {"absolute_floor", "relative_fraction"}, "Explicit absolute floor and relative fraction required")
        pair = [budget["absolute_floor"], budget["relative_fraction"]]
        _require(all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pair), "Numeric budget values required")
        values.append(pair)
    try:
        values = np.asarray(values, dtype=float)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Unrepresentable budget values") from error
    _require(np.isfinite(values).all() and (values[:, 0] > 0).all() and (values[:, 1] >= 0).all(), "Finite positive floors and nonnegative relative fractions required")
    return values[:, 0], values[:, 1]


def sectional_coefficient_caps(context):
    """Translate optional per-unit-span load caps; no full-wing or safety inference."""
    required = {"mode", "rho_kg_m3", "speed_m_s", "chord_m"}
    _require(isinstance(context, dict) and required.issubset(context) and
             not set(context) - required - set(LOAD_CAPS), "Explicit 2D sectional SI context required")
    _require(context["mode"] == "section_2d_per_unit_span", "Finite-wing load conversion is not supported")
    keys = ("rho_kg_m3", "speed_m_s", "chord_m")
    rho, speed, chord = np.asarray([_scalar(context[k], k) for k in keys], dtype=float)
    _require(np.isfinite([rho, speed, chord]).all() and min(rho, speed, chord) > 0, "Positive finite sectional context required")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scales = np.array([.5*rho*speed**2*chord, .5*rho*speed**2*chord, .5*rho*speed**2*chord**2])
    _require(np.isfinite(scales).all() and (scales > 0).all(), "Unrepresentable sectional load scales")
    caps = np.full(3, np.inf)
    for i, key in enumerate(LOAD_CAPS):
        if key in context:
            value = _scalar(context[key], key)
            _require(value > 0, "Positive finite load-error cap required")
            caps[i] = value/scales[i]
            _require(np.isfinite(caps[i]) and caps[i] > 0, "Unrepresentable coefficient cap")
    return caps


def evaluate(prediction, reference, profile, *, context=None, multiplier=1.):
    """Score every row against reference-based budgets, with numerical failures failing."""
    prediction, reference = np.asarray(prediction), np.asarray(reference)
    _require(prediction.dtype.kind in "iuf" and reference.dtype.kind in "iuf" and
             prediction.shape == reference.shape and prediction.ndim == 2 and prediction.shape[1] == 3 and len(reference) > 0,
             "Aligned real numeric (n, 3) predictions and references required")
    prediction, reference = prediction.astype(float), reference.astype(float)
    _require(np.isfinite(reference).all() and (reference[:, 1] > 0).all(), "Invalid reference coefficients must be resolved, not ignored")
    multiplier = _scalar(multiplier, "budget sensitivity multiplier")
    _require(multiplier > 0, "Positive budget sensitivity multiplier required")
    floor, relative = coefficients(profile)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        limits = np.maximum(floor, relative*np.abs(reference))*multiplier
    _require(np.isfinite(limits).all() and (limits > 0).all(), "Unrepresentable coefficient budgets")
    if context is not None:
        limits = np.minimum(limits, sectional_coefficient_caps(context))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        errors = np.abs(prediction-reference)
        scores = errors/limits
    valid_prediction = np.isfinite(prediction).all(axis=1) & (prediction[:, 1] > 0)
    # Cancellation at a nonzero reference can move an inclusive boundary by a few ULPs.
    with np.errstate(over="ignore", invalid="ignore"):
        roundoff = 8*np.finfo(float).eps*np.maximum.reduce([np.abs(prediction), np.abs(reference), limits])
        passed = np.isfinite(scores) & (errors <= limits+roundoff) & valid_prediction[:, None]
    scores = np.where(np.isfinite(scores) & valid_prediction[:, None], scores, np.inf)
    return {"absolute_errors": errors, "limits": limits, "normalized_errors": scores,
            "coefficient_pass": passed, "joint_pass": passed.all(axis=1),
            "valid_prediction": valid_prediction, "boundary_roundoff_allowance": roundoff,
            "qualification": "Observed source/reference agreement only, not confidence or automatic acceptance"}


def zero_failure_lower_bound(independent_geometries, *, statistical_confidence=.95):
    """Exact one-sided binomial bound for the special all-pass case, under stated assumptions."""
    _require(type(independent_geometries) is int and independent_geometries > 0,
             "A positive count of independent geometries is required, not polar rows")
    statistical_confidence = _scalar(statistical_confidence, "statistical confidence")
    _require(0 < statistical_confidence < 1, "Statistical confidence must lie strictly in (0,1)")
    count = _scalar(independent_geometries, "independent geometry count")
    return float((1-statistical_confidence)**(1/count))
